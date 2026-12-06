"""Independent read-only audit of observed/hidden cross-area LIF archives.

Rebins actual endpoint events, reconstructs delayed conductance and adaptation,
recomputes TRAIN moments/selection and checks every persisted graph/current map.
It never calls a network simulator. --available checks immutable completed raw
candidate checkpoints before the main manifest exists; final mode also checks
all case mappings, CSVs, zero-gate journals, and frozen input/output hashes.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.stats import wasserstein_distance

from audit_mechanistic_adaptation import sha, close, exact, rates, dispersion, fano_w1, inverse_current
from audit_mechanistic_rise import external_profile
import mechanistic_crossarea_experiment as experiment

engine=experiment.engine
fit=experiment.fit
lif=experiment.lif
timing=experiment.timing
INPUT=experiment.OUT
OUT=lif.ROOT/'results/mechanistic_crossarea_audit'


def curve(counts,area,weights):
    mean=np.einsum('r,rtu->tu',weights/weights.sum(),counts)/.01
    return np.column_stack([mean[:,area==a].mean(1) for a in (0,1)])


def rebin(result,p,nobs,width_s):
    width=round(width_s/p.dt_s);first=round((-.25-p.start_s)/p.dt_s);nb=round(.75/width_s)
    trial=result['spike_trial'];unit=result['spike_unit'];bins=(result['spike_step']-first)//width
    take=(unit<nobs)&(bins>=0)&(bins<nb)
    flat=(trial[take].astype(np.int64)*nb+bins[take])*nobs+unit[take]
    return np.bincount(flat,minlength=int(result['n_trials'])*nb*nobs).reshape(int(result['n_trials']),nb,nobs)


def read_result(archive,p,prefix):
    keys=('spike_step','spike_trial','spike_unit','spike_pre_reset_mv','trace_times_s','voltage_trace_mv',
          'g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','adaptation_trace_pa',
          'final_voltage_mv','final_g_exc_ns','final_g_inh_ns','final_adaptation_pa','delivered_conductance_ns',
          'n_trials','simulation_seed','rise_trace','q_exc_trace','q_inh_trace','recruitment_trace','exc_drive_trace','inh_drive_trace')
    answer={key:archive[prefix+key] for key in keys}
    answer['spike_time_s']=p.start_s+answer['spike_step']*p.dt_s
    return answer


def isi(result,area):
    unit=result['spike_unit'];time=result['spike_time_s'];take=(unit<len(area))&(time>=0)&(time<.5)
    tr=result['spike_trial'][take];un=unit[take];steps=result['spike_step'][take]
    order=np.lexsort((steps,un,tr));tr=tr[order];un=un[order];t=time[take][order]
    same=(tr[1:]==tr[:-1])&(un[1:]==un[:-1]);gaps=np.diff(t)[same];a=area[un[1:][same]]
    den=np.array([(a==j).sum() for j in (0,1)],float)
    num=np.array([[(gaps[a==j]<x-1e-12).sum() for x in (.001,.002,.005,.010,.020)] for j in (0,1)],float)
    return num,den


def physical(result,network,p,mechanism,profiles):
    """Recover actual causal states from saved events, not network reruns."""
    n=len(network['area']);nr=int(result['n_trials']);nobs=network['n_observed'];ns=round((p.end_s-p.start_s)/p.dt_s)
    s=result['spike_step'];tr=result['spike_trial'];u=result['spike_unit']
    assert s.shape==tr.shape==u.shape==result['spike_pre_reset_mv'].shape
    assert np.all((s>=1)&(s<=ns)) and np.all((tr>=0)&(tr<nr)) and np.all((u>=0)&(u<n))
    assert np.all(np.isfinite(result['spike_pre_reset_mv'])) and np.all(result['spike_pre_reset_mv']>=p.threshold_mv)
    order=np.lexsort((s,u,tr));ss=s[order];tt=tr[order];uu=u[order]
    same=(tt[1:]==tt[:-1])&(uu[1:]==uu[:-1]);gaps=np.diff(ss)[same]
    assert np.all(gaps>=int(np.ceil(p.refractory_s/p.dt_s-1e-12)))
    # START conductance includes arrivals stamped sourceEND+delay; the final
    # endpoint does not process a new arrival. Channel0 diagnostics are omitted
    # by the engine, but its conductance is reconstructed here as well.
    impulses=[np.zeros((ns+1,n)),np.zeros((ns+1,n))];delivered=np.zeros((10,n))
    delay=np.rint(network['channel_delays_s']/p.dt_s).astype(int)
    for c,d in enumerate(delay):
        arriving=s+d;take=arriving<ns
        source_counts=np.bincount(u[take],minlength=n)
        if c:delivered[c]=(network['active_weights_exc_ns'][c]+network['active_weights_inh_ns'][c])@source_counts
        select=take&(tr==0)
        for kind,key in enumerate(('active_weights_exc_ns','active_weights_inh_ns')):
            weights=network[key][c]
            for source in np.unique(u[select]):
                targets=np.flatnonzero(weights[:,source]);arrival=arriving[select&(u==source)]
                if len(targets):np.add.at(impulses[kind],(arrival[:,None],targets[None,:]),weights[targets,source][None,:])
    close(result['delivered_conductance_ns'],delivered,'independent alltrial delivered increments',atol=1e-7)
    trace_steps=np.rint((result['trace_times_s']-p.start_s)/p.dt_s).astype(int)
    exact(trace_steps,np.r_[np.arange(0,ns,p.record_every_n),ns],'trace START/end grid')
    for impulse,tau,key,final in zip(impulses,(p.exc_tau_s,p.inh_tau_s),('g_exc_trace_ns','g_inh_trace_ns'),('final_g_exc_ns','final_g_inh_ns')):
        recovered=lfilter([1.],[1.,-np.exp(-p.dt_s/tau)],impulse,axis=0)
        np.testing.assert_allclose(result[key],recovered[trace_steps],atol=2e-5,rtol=2e-6,err_msg='event-derived delayed '+key)
        np.testing.assert_allclose(result[final][0],recovered[-1],atol=1e-10,rtol=1e-9)
    rho=np.exp(-p.dt_s/mechanism.adaptation_tau_s);jump=mechanism.adaptation_jump_pa
    innovation=np.zeros((ns+1,n));take=tr==0;np.add.at(innovation,(s[take],u[take]),jump)
    recovered=lfilter([1.],[1.,-rho],innovation,axis=0)
    np.testing.assert_allclose(result['adaptation_trace_pa'],recovered[trace_steps],atol=5e-5,rtol=2e-6)
    final=np.bincount(tr.astype(np.int64)*n+u,weights=jump*np.exp(-(ns-s)*p.dt_s/mechanism.adaptation_tau_s),minlength=nr*n).reshape(nr,n)
    close(result['final_adaptation_pa'],final,'alltrial event-derived final adaptation',atol=1e-9)
    for key in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','adaptation_trace_pa','final_voltage_mv','final_g_exc_ns','final_g_inh_ns','final_adaptation_pa'):
        assert np.all(np.isfinite(result[key])),key
    assert np.all(result['g_exc_trace_ns']>=0) and np.all(result['g_inh_trace_ns']>=0)
    assert np.all(result['final_g_exc_ns']>=0) and np.all(result['final_g_inh_ns']>=0)
    source=np.r_[network['observed_area'],np.repeat([0,1,-1,-1,2],4)]
    ed=np.column_stack([np.column_stack([x['exc_drive'] for x in profiles]),np.mean([x['exc_drive'] for x in profiles],axis=0),np.zeros(ns+1)])
    idr=np.column_stack([np.column_stack([x['inh_drive'] for x in profiles]),np.mean([x['inh_drive'] for x in profiles],axis=0),np.zeros(ns+1)])
    # Final visual/current trace intentionally repeats the last START current.
    current_step=np.minimum(trace_steps,ns-1)
    expected=np.where(network['inhibitory'],network['visual_current_inh_pa']*idr[current_step[:,None],source],network['visual_current_exc_pa']*ed[current_step[:,None],source])
    np.testing.assert_allclose(result['visual_current_trace_pa'],expected,atol=5e-5,rtol=2e-6)
    fields={'rise_trace':'rise','q_exc_trace':'q_exc','q_inh_trace':'q_inh','recruitment_trace':'recruitment','exc_drive_trace':'exc_drive','inh_drive_trace':'inh_drive'}
    for key,field in fields.items():np.testing.assert_allclose(result[key],np.column_stack([x[field][trace_steps] for x in profiles]),atol=2e-7,rtol=2e-6)
    post=(result['spike_time_s']>=0)&(result['spike_time_s']<.5)
    by_unit=np.bincount(u[post],minlength=n)/(nr*.5);pools=network['hidden_pool_indices']
    return dict(events=len(s),observed_events=int((u<nobs).sum()),hidden_events=int((u>=nobs).sum()),
                pool_rate_hz=by_unit[pools].mean(1),pool_e_rate_hz=by_unit[pools[:,:3]].mean(1),pool_i_rate_hz=by_unit[pools[:,3]],delivered_conductance_ns=delivered)


def audit_network(z,prefix,expected,p,currents,family,strength):
    active=engine.configure(expected,currents,family,strength)
    for key in ('area','observed_area','inhibitory','readout_indices','observed_counts','hidden_pool_indices','hidden_currents','labels','graph_seed','weights_exc_ns','weights_inh_ns','active_weights_exc_ns','active_weights_inh_ns','channel_delays_s','channel_names','baseline_current_pa','visual_current_exc_pa','visual_current_inh_pa','observed_currents'):
        exact(z[prefix+key],active[key],'reconstructed graph/current '+key)
    nobs=active['n_observed'];inh=active['inhibitory'];area=active['observed_area'];cross=area[:,None]!=area[None,:]
    exact(active['readout_indices'],np.arange(nobs),'fixed observed readout')
    for pool in active['hidden_pool_indices']:exact(inh[pool],[False,False,False,True],'synthetic3E1I pool')
    e=active['active_weights_exc_ns'];i=active['active_weights_inh_ns']
    assert np.all(e>=0) and np.all(i>=0) and not e[:,:,inh].any() and not i[:,:,~inh].any()
    assert not e[:,:nobs,:nobs][:,cross].any() and not i[:,:nobs,:nobs][:,cross].any()
    outputs={'local':(), 'shared':(8,9),'direct_ff':(2,),'direct_fb':(3,),'direct_bidir':(2,3),'relay_ff':(5,),'relay_fb':(7,),'relay_bidir':(5,7)}[family]
    for c in range(2,10):
        scale=(strength if (5 if c==4 else 7) in outputs else .6) if c in (4,6) else (strength if c in outputs else 0.)
        exact(e[c],expected['weights_exc_ns'][c]*scale,'explicit route gate and both-leg strength')
        assert not i[c].any()
        _,source=np.nonzero(e[c]);assert np.all(source>=nobs) and not inh[source].any()
    return active


def calibration(z,parent,p,target,profiles,area,observed_inhibitory):
    initial=parent['regional_parameters'];base=initial[:2].copy();gain=np.ones(2)
    mean_e=np.array([x['exc_drive'][:-1][(x['times'][:-1]>=0)&(x['times'][:-1]<.5)].sum()*p.dt_s/.5 for x in profiles])
    mean_i=np.array([x['inh_drive'][:-1][(x['times'][:-1]>=0)&(x['times'][:-1]<.5)].sum()*p.dt_s/.5 for x in profiles])
    fraction=np.array([observed_inhibitory[area==a].mean() for a in (0,1)])
    budget=(1-fraction)*initial[2:4]*mean_e+fraction*initial[4:6]*mean_i;maximum=np.maximum(initial[2:4],initial[4:6])
    close(z['calibration_mean_visual_budget_pa'],budget,'independent actual E/I meanvisual geometry')
    exact(z['calibration_max_parent_visual_amplitude_pa'],maximum,'visual maximum')
    exact(z['calibration_n_trials'],[96,96,576],'matched three evaluation budgets')
    exact(z['calibration_seeds'],np.array([parent['training_seeds']+83000001,parent['training_seeds']+83000001,parent['training_seeds']]),'TRAIN-only calibration/final seeds')
    for k in range(3):
        close(z['calibration_baseline'][k],base,'analytic baseline calibration');close(z['calibration_gains'][k],gain,'analytic commonvisualgain')
        currents=np.r_[base,initial[2:4]*gain,initial[4:6]*gain];close(z['calibration_parameters'][k],currents,'all calibration current maps')
        if k==2:break
        measured=z['calibration_rates'][k].mean(0);next_base=np.clip(base+np.clip(.8*(inverse_current(target[:2],p)-inverse_current(measured[:2],p)),-50,50),0,500)
        delta=next_base-base;wanted=.8*(inverse_current(target[2:],p)-inverse_current(measured[2:],p))-delta
        identifiable=(budget>1e-12)&(maximum>0);dg=np.divide(wanted,budget,out=np.zeros(2),where=identifiable)
        limit=np.divide(100.,maximum,out=np.zeros(2),where=maximum>0);upper=np.divide(700.,maximum,out=np.zeros(2),where=maximum>0)
        next_gain=np.where(identifiable,np.clip(gain+np.clip(dg,-limit,limit),0,upper),gain)
        close(z['calibration_actual_baseline_delta_pa'][k],delta,'actual bounded baseline delta');close(z['calibration_desired_visual_mean_delta_pa'][k],wanted,'baseline-subtracted visual delta')
        close(z['calibration_actual_gain_delta'][k],next_gain-gain,'bounded gain delta');exact(z['calibration_visual_gain_identified'][k],identifiable,'unidentifiedgain retained flag')
        base,gain=next_base,next_gain
    close(z['observed_currents'],currents,'final independently reconstructed observed currents')
    # Use saved last-bit currents for the exact network-map contract after
    # independently validating the analytic update (equivalent f-I formulas
    # can differ by a few floating-point ulps).
    return z['observed_currents']


def score_row(z,parent,target,stats,rates_graph,scores):
    area=parent['area'];rate=rates_graph.mean(0);band=np.maximum(1,.1*target['rates']);error=abs(rate-target['rates'])
    row=json.loads(z['training_statistics_json'].item())
    expected=dict(rate_closure_pass=bool(np.all(error<=band)),fano_valid=bool(all(np.isfinite(x['fano']).all() for x in stats)),
        training_fano_distance=float(np.mean([fano_w1(target['stats']['fano'],x['fano'],area) for x in stats])),training_timing_score=float(np.mean(scores)),
        training_timing_graph0=scores[0],training_timing_graph1=scores[1],max_rate_violation=float(np.maximum(error/band-1,0).max()),
        mean_relative_rate_error=float(np.mean(error/np.maximum(target['rates'],1))),max_absolute_rate_error_hz=float(error.max()))
    for k,name in enumerate(('cip_baseline','v3a_baseline','cip_post','v3a_post')):
        expected['training_'+name+'_rate_hz']=rate[k];expected['target_'+name+'_rate_hz']=target['rates'][k]
    for key,value in expected.items():
        if isinstance(value,bool):assert row[key]==value,key
        else:close(row[key],value,'raw TRAIN selection statistic '+key)
    return row


def context_for(pair_index,fold):
    names,tag,path,parent,record,p,mechanism,pulses=experiment.read_case(pair_index,fold);area=parent['area']
    # Re-use independent exact-tick parent observations, not candidate outcomes.
    raw=timing.real_population_events(names);train=np.isin(raw['source_rows'],parent['train_rows'])
    exact(raw['source_rows'][train],parent['train_rows'],'TRAIN source rows')
    training=timing.subset_recordings(raw,train)
    reference=timing.prepare_reference(training['measures'],training['condition'],training['group'],training['weights'],taus_s=[.005],required_conditions=np.arange(96))
    target=dict(rates=rates(parent['real_train_counts'],area,parent['real_train_weights']),stats=dispersion(parent['real_train_counts'],parent['real_train_conditions'],parent['real_train_groups'],parent['real_train_weights'],area))
    close(target['rates'],parent['target_training_rates'],'parent actual TRAIN targets')
    data=fit.real_data(names);test=np.isin(data['group'],fit.coarse.FOLDS[fold])
    exact(data['source_rows'][test],parent['test_rows'],'actual OUTER source rows')
    exact(data['binned_counts'][~test],parent['real_train_counts'],'raw MAT TRAIN counts')
    exact(data['fine_counts5ms'][test],parent['real_counts5ms'],'raw MAT OUTER counts')
    numer=np.einsum('r,ruk->uk',data['weights'][test],data['isi_numerators'][test]);denom=np.einsum('r,ru->u',data['weights'][test],data['isi_denominators'][test])
    real_isi=(np.array([numer[area==a].sum(0) for a in (0,1)]),np.array([denom[area==a].sum() for a in (0,1)]))
    profiles=[external_profile(p,float(parent['regional_arrival_s'][a]),float(parent['regional_rise_tau_s'][a])) for a in (0,1)]
    assert mechanism.adaptation_tau_s==.2 and mechanism.adaptation_jump_pa==25 and mechanism.exc_u==4 and mechanism.exc_tau_s==.2
    nets={split:experiment.networks_from_case(parent,p,parent[key]) for split,key in (('train','train_graph_seeds'),('outer','test_graph_seeds'))}
    return dict(parent=parent,p=p,mechanism=mechanism,target=target,profiles=profiles,nets=nets,reference=reference,parent_path=path,tag=tag,real_isi=real_isi)


def audit_raw(path,context):
    journal_path=path.with_name(path.name.replace('_raw.npz','_journal.json'));journal=json.loads(journal_path.read_text());digest=sha(path)
    assert journal['output_sha256']==digest and journal['provenance']==experiment.provenance_record(context['parent_path'])
    parent=context['parent'];p=context['p'];area=parent['area'];nu=len(area);target=context['target'];physical_rows=[];train_stats=[];train_rates=[];scores=[]
    with np.load(path,allow_pickle=False) as z:
        index=int(z['candidate_index']);family,strength=experiment.CANDIDATES[index]
        assert str(z['candidate_name'])==experiment.MODEL_NAMES[index] and str(z['family'])==family and float(z['strength_ns'])==strength
        assert str(z['source_sha256'])==sha(experiment.__file__) and str(z['engine_sha256'])==sha(engine.__file__)
        currents=calibration(z,parent,p,target['rates'],context['profiles'],area,context['nets']['train'][0]['inhibitory'][:nu])
        for split,nr in (('train',576),('outer',192)):
            for g in (0,1):
                prefix=f'{split}_graph{g}_';network=audit_network(z,prefix+'network_',context['nets'][split][g],p,currents,family,strength)
                result=read_result(z,p,prefix);assert int(result['n_trials'])==nr and int(result['simulation_seed'])==int(parent['training_seeds' if split=='train' else 'test_seeds'][g])
                diagnostics=physical(result,network,p,context['mechanism'],context['profiles']);physical_rows.append({key:diagnostics[key] for key in ('events','observed_events','hidden_events')})
                split_name='training' if split=='train' else 'outer'
                for key in ('pool_rate_hz','pool_e_rate_hz','pool_i_rate_hz','delivered_conductance_ns'):close(z[split_name+'_'+key][g],diagnostics[key],'recount '+split_name+' '+key,atol=1e-7)
                counts=rebin(result,p,nu,.01);exact(z['train_counts10ms' if split=='train' else 'outer_counts5ms'][g],counts if split=='train' else rebin(result,p,nu,.005),'raw observed endpoint count rebin')
                cond,group,weights=(parent['sim_train_conditions'],parent['sim_train_groups'],parent['sim_train_weights']) if split=='train' else (parent['sim_conditions'],parent['sim_groups'],parent['sim_weights'])
                stats=dispersion(counts,cond,group,weights,area);close(z[split_name+'_fano'][g],stats['fano'],'independent adjusted Fano');close(z[split_name+'_covariance'][g],stats['covariance'],'independent adjusted covariance')
                close(z[split_name+'_area_psth_hz'][g],curve(counts,area,weights),'raw area population curve')
                if split=='train':
                    train_stats.append(stats);train_rates.append(rates(counts,area,weights))
                    measures=timing.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],nr,network['area'],network['readout_indices'],expected_observed_counts=tuple(network['observed_counts']))
                    scores.append(float(timing.score_mean_embedding(context['reference'],measures,cond,group,weights)['score']))
                else:
                    # Reconstruct all published fixed-arm OUTER metrics from
                    # raw events and independently collapsed moments.
                    actual=parent['real_counts5ms'].reshape(len(parent['real_counts5ms']),75,2,nu).sum(2)
                    truth=dispersion(actual,parent['real_conditions'],parent['real_groups'],parent['real_weights'],area);actual_curve=curve(actual,area,parent['real_weights']);sim_curve=curve(counts,area,weights)
                    row=json.loads(z['outer_metrics_json'].item())[g];sd=np.sqrt(np.maximum(np.diag(truth['covariance']),.05))
                    checks=dict(area_psth_rmse_hz=np.sqrt(np.mean((actual_curve[25:]-sim_curve[25:])**2)),covariance_error=np.linalg.norm((stats['covariance']-truth['covariance'])/(sd[:,None]*sd[None,:])),fano_distribution_w1=fano_w1(truth['fano'],stats['fano'],area),cross_covariance_sim=stats['covariance'][0,1])
                    for key,value in checks.items():close(row[key],value,'recomputed OUTER metric '+key)
                    generated_isi=isi(result,area)
                    real_isi=context['real_isi'];real_cdf=np.divide(real_isi[0],real_isi[1][:,None],out=np.zeros((2,5)),where=real_isi[1][:,None]>0)
                    sim_cdf=np.divide(generated_isi[0],generated_isi[1][:,None],out=np.zeros((2,5)),where=generated_isi[1][:,None]>0)
                    close(row['isi_cdf_mae'],np.mean(abs(real_cdf-sim_cdf)),'raw physical ISI CDF error')
                    for a,label in enumerate(('cip','v3a')):
                        close(row[label+'_psth_rmse_hz'],np.sqrt(np.mean((actual_curve[25:,a]-sim_curve[25:,a])**2)),'OUTER area RMSE')
                        close(row[label+'_population_variance_sim'],stats['covariance'][a,a],'OUTER population variance')
        close(z['training_rates'],train_rates,'raw final576TRAIN meanrates');close(z['calibration_rates'][-1],train_rates,'calibration finalrateclosure')
        close(z['training_timing_scores'],scores,'raw endpoint tau5 signed TRAIN scores')
        row=score_row(z,parent,target,train_stats,np.asarray(train_rates),scores)
    assert row==journal['result']['training']
    return dict(all_checks_passed=True,path=str(path),sha256=digest,journal_sha256=sha(journal_path),audit_script_sha256=sha(__file__),candidate_index=index,training=row,physical_runs=4,events=sum(x['events'] for x in physical_rows),observed_events=sum(x['observed_events'] for x in physical_rows),hidden_events=sum(x['hidden_events'] for x in physical_rows))


def select(rows):
    rows=[dict(row) for row in rows];ref=rows[0]['training_fano_distance'];limit=ref+max(.2,.25*ref)
    for row in rows:
        row['fano_guard_pass']=bool(row['training_fano_distance']<=limit);row['eligible']=bool(row['rate_closure_pass'] and row['fano_valid'] and row['fano_guard_pass'])
    def pick(indices):
        eligible=[i for i in indices if rows[i]['eligible']]
        return (min(eligible,key=lambda i:rows[i]['training_timing_score']),False) if eligible else (min(indices,key=lambda i:(rows[i]['max_rate_violation'],rows[i]['mean_relative_rate_error'],rows[i]['training_timing_score'])),True)
    winner,failed=pick(list(range(15)));families={name:pick([i for i,row in enumerate(rows) if row['family']==name]) for name in engine.FAMILIES}
    return rows,winner,failed,families


def compare_csv(actual,expected):
    assert set(actual)==set(expected),(set(actual)-set(expected),set(expected)-set(actual))
    for key,value in expected.items():
        if isinstance(value,(bool,np.bool_)):assert actual[key]==str(bool(value)),key
        elif isinstance(value,(int,float,np.integer,np.floating)):close(float(actual[key]),value,'CSV '+key)
        else:assert actual[key]==str(value),(key,actual[key],value)


def final_case(path,records):
    journal=json.loads(path.with_name(path.name.replace('_fit.npz','_journal.json')).read_text())
    assert journal['output_sha256']==sha(path)
    rows,winner,failed,families=select([value['training'] for value in sorted(records,key=lambda x:x['candidate_index'])])
    expected_outer=[];raw_outer=[]
    with np.load(path,allow_pickle=False) as z:
        assert int(z['selected_candidate_index'])==winner and bool(z['no_eligible_candidate'])==failed
        exact(z['candidate_eligible'],[r['eligible'] for r in rows],'independent overall eligibility')
        exact(z['family_selected_indices'],[families[name][0] for name in engine.FAMILIES],'independent withinfamily choice')
        exact(z['family_no_eligible_candidate'],[families[name][1] for name in engine.FAMILIES],'familyfallback flags')
        for index,record in enumerate(sorted(records,key=lambda x:x['candidate_index'])):
            assert str(z['archive_paths'][index])==record['path'] and str(z['archive_sha256'][index])==record['sha256']
            with np.load(record['path'],allow_pickle=False) as raw:
                this_outer=json.loads(raw['outer_metrics_json'].item());raw_outer.append(this_outer)
                expected_outer.extend(dict(row,no_eligible_candidate=not rows[index]['eligible']) for row in this_outer)
                for public,key in {'all_parameters':'observed_currents','all_train_counts':'train_counts10ms','all_sim_counts5ms':'outer_counts5ms','all_training_rates':'training_rates','all_training_timing_scores':'training_timing_scores','all_training_fano':'training_fano','all_training_covariance':'training_covariance','all_sim_area_psth_hz':'outer_area_psth_hz','all_sim_test_fano':'outer_fano','all_sim_test_covariance':'outer_covariance','all_training_pool_rate_hz':'training_pool_rate_hz','all_outer_pool_rate_hz':'outer_pool_rate_hz','all_training_delivered_conductance_ns':'training_delivered_conductance_ns','all_outer_delivered_conductance_ns':'outer_delivered_conductance_ns'}.items():exact(z[public][index],raw[key],'complete case/raw mapping '+public)
        exact(z['sim_counts5ms'],z['all_sim_counts5ms'][winner],'selectedcounts exactfixedarm')
        assert rows==journal['result']['candidates']
        expected_outer.extend(dict(row,model='selected',no_eligible_candidate=failed) for row in raw_outer[winner])
        for family,(index,invalid) in families.items():expected_outer.extend(dict(row,model='family_'+family,no_eligible_candidate=invalid) for row in raw_outer[index])
        parent_path=experiment.regional.OUT/path.name.replace('_fit.npz','_local_only_fit.npz');parent_journal=json.loads(parent_path.with_name(parent_path.name.replace('_fit.npz','_journal.json')).read_text())
        expected_outer.extend(dict(row,model='historical_regional',candidate='historical_regional',candidate_index=-1,family='historical_regional',strength_ns=0.) for row in parent_journal['result']['outer'] if row['model']=='selected')
        assert expected_outer==journal['result']['outer']
        choice=dict(pair=str(z['pair']),fold=int(z['fold']),selected_candidate=experiment.MODEL_NAMES[winner],selected_candidate_index=winner,selected_family=rows[winner]['family'],selected_strength_ns=rows[winner]['strength_ns'],no_eligible_candidate=failed,n_eligible=sum(row['eligible'] for row in rows),training_timing_score=rows[winner]['training_timing_score'],matched_local_timing_score=rows[0]['training_timing_score'])
        assert choice==journal['result']['choice']
    return dict(all_checks_passed=True,path=str(path),sha256=sha(path),candidates=rows,selected=winner,no_eligible_candidate=failed,families=families,outer=expected_outer,choice=choice)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input-dir',type=Path,default=INPUT);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--available',action='store_true');parser.add_argument('--limit',type=int);args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True);records=[];cases=[];audit_sha=sha(__file__)
    for pair,names in enumerate(fit.coarse.PAIRS):
        tag='_'.join(names)
        for fold in range(4):
            paths=[args.input_dir/'raw'/f'{tag}_fold{fold}_{name}_raw.npz' for name in experiment.MODEL_NAMES]
            paths=[p for p in paths if p.is_file() and p.with_name(p.name.replace('_raw.npz','_journal.json')).is_file()]
            if not paths:continue
            context=None;case_records=[]
            for path in paths:
                cache=args.output_dir/(path.stem+'_audit.json');record=json.loads(cache.read_text()) if cache.exists() else None
                if record is None or record['sha256']!=sha(path) or record['audit_script_sha256']!=audit_sha or record['journal_sha256']!=sha(path.with_name(path.name.replace('_raw.npz','_journal.json'))):
                    if context is None:context=context_for(pair,fold)
                    record=audit_raw(path,context);cache.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
                    print(json.dumps(dict(status='raw_audit_pass',pair='/'.join(names),fold=fold,candidate=record['training']['candidate'])),flush=True)
                assert record['all_checks_passed'];records.append(record);case_records.append(record)
                if args.limit and len(records)>=args.limit:break
            case_path=args.input_dir/f'{tag}_fold{fold}_fit.npz'
            case_journal=case_path.with_name(case_path.name.replace('_fit.npz','_journal.json'))
            if len(case_records)==15 and case_path.is_file() and case_journal.is_file():cases.append(final_case(case_path,case_records))
            if args.limit and len(records)>=args.limit:break
        if args.limit and len(records)>=args.limit:break
    summary=dict(all_checks_passed=True,fits=len(cases),candidate_archives=len(records),physical_runs=4*len(records),events=sum(r['events'] for r in records),observed_events=sum(r['observed_events'] for r in records),hidden_events=sum(r['hidden_events'] for r in records),script_sha256=audit_sha,scope='Read-only event-derived counts/delayed conductance/adaptation/visualcurrent plus graph/readout/routing/calibration/TRAINselection audit. Kernel timing independently recomputed from raw events through frozen mathematically tested timing helper. No model rerun.')
    if not args.available:
        manifest=json.loads((args.input_dir/'manifest.json').read_text());assert manifest['status']=='complete' and len(cases)==16 and len(records)==240
        assert manifest['script_sha256']==sha(experiment.__file__)
        for path,digest in manifest['input_sha256'].items():assert sha(path)==digest,path
        for name,digest in manifest['output_fit_sha256'].items():assert sha(args.input_dir/name)==digest,name
        for name,digest in manifest['raw_output_sha256'].items():assert sha(args.input_dir/name)==digest,name
        for name,digest in manifest['mat_sha256'].items():
            path=lif.ROOT/'data'/f'{name}.mat';assert sha(path)==digest,str(path)
        for case in cases:
            expected=experiment.provenance_record(experiment.regional.OUT/Path(case['path']).name.replace('_fit.npz','_local_only_fit.npz'))
            journal=json.loads(Path(case['path']).with_name(Path(case['path']).name.replace('_fit.npz','_journal.json')).read_text());assert journal['provenance']==expected
        candidate_csv=list(csv.DictReader((args.input_dir/'training_candidates.csv').open()));assert len(candidate_csv)==240
        expected_rows=[row for case in cases for row in case['candidates']]
        for actual,expected in zip(candidate_csv,expected_rows):compare_csv(actual,expected)
        choice_csv=list(csv.DictReader((args.input_dir/'selection.csv').open()));assert len(choice_csv)==16
        for actual,case in zip(choice_csv,cases):compare_csv(actual,case['choice'])
        family_csv=list(csv.DictReader((args.input_dir/'family_selection.csv').open()));assert len(family_csv)==128
        family_expected=[dict(pair=case['choice']['pair'],fold=case['choice']['fold'],family=family,index=index,candidate=experiment.MODEL_NAMES[index],no_eligible_candidate=invalid) for case in cases for family,(index,invalid) in case['families'].items()]
        for actual,expected in zip(family_csv,family_expected):compare_csv(actual,expected)
        outer_csv=list(csv.DictReader((args.input_dir/'outer_metrics.csv').open()));outer_expected=[row for case in cases for row in case['outer']];assert len(outer_csv)==len(outer_expected)==800
        for actual,expected in zip(outer_csv,outer_expected):
            for key in set(actual)-set(expected):assert actual[key]=='',(key,actual[key])
            compare_csv({key:actual[key] for key in expected},expected)
        zero=json.loads((args.input_dir/'zero_preflight_summary.json').read_text());assert zero['pass_'] and zero['physical_runs']==32 and len(zero['results'])==16
        for entry in zero['results']:
            assert entry['pass'] and len(entry['graphs'])==2 and all(r['events_states_counts_exact'] and r['n_trials']==192 for r in entry['graphs'])
            pair=entry['pair'].replace('/','_');parent=experiment.regional.OUT/f'{pair}_fold{entry["fold"]}_local_only_fit.npz';assert entry['provenance']==experiment.provenance_record(parent)
        summary.update(frozen_inputs=len(manifest['input_sha256']),zero_output_exact_gate_cases=16,zero_output_exact_gate_physical_runs=32,zero_gate_scope='Frozen simulator assertions+journals verified; raw zero-gate arrays were not archived, so not independently recounted.',csv_candidate_rows=240,csv_outer_rows=800,csv_choices=16,csv_family_choices=128)
    target=args.output_dir/('available_audit.json' if args.available else 'final_audit.json');target.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
