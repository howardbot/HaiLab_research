from pathlib import Path
from dataclasses import asdict,replace
import csv,hashlib,json,sys
import numpy as np
sys.path.insert(0,str(Path.cwd()/'analysis'))
import mechanistic_crossarea_pulses as pulse
root=pulse.OUT;sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda name:list(csv.DictReader((root/name).open()))
m=json.loads((root/'manifest.json').read_text());assert m['script_sha256']==sha(pulse.__file__)
for path,digest in m['input_sha256'].items():assert sha(path)==digest,path
assert len(m['files'])==384 and {r['file'] for r in m['files']}=={p.name for p in root.glob('*.npz')}
for row in m['files']:assert sha(root/row['file'])==row['sha256']
for name,digest in m['output_csv_sha256'].items():assert sha(root/name)==digest
parent=json.loads((pulse.FIT_DIR/'manifest.json').read_text());assert parent['rows']['fits']==16 and len(parent['raw_output_sha256'])==240
for name,digest in parent['output_fit_sha256'].items():assert sha(pulse.FIT_DIR/name)==digest
for name,digest in parent['raw_output_sha256'].items():assert sha(pulse.FIT_DIR/name)==digest
for path,digest in parent['input_sha256'].items():assert sha(path)==digest
arows=read('area_incremental_response.csv');urows=read('unit_incremental_response.csv');irows=read('input_integrals.csv');routes=read('delivered_routes.csv');prefix=read('prefix_checks.csv')
assert len(arows)==384 and len(urows)==3648 and len(irows)==768 and len(routes)==3840 and len(prefix)==576
assert all(r['full_observed_hidden_events_states_exact']=='True' for r in prefix)
key=lambda r:(r['pair'],r['family'],int(r['graph_index']),r['case'],r['area'])
ai={key(r):r for r in arows};ii={key(r):r for r in irows};ui={(r['pair'],r['family'],int(r['graph_index']),r['case'],r['synthetic_unit']):r for r in urows};ri={(r['pair'],r['family'],int(r['graph_index']),r['case'],int(r['channel_index'])):r for r in routes}
assert len(ai)==384 and len(ii)==768 and len(ui)==3648 and len(ri)==3840
training=list(csv.DictReader((pulse.FIT_DIR/'training_candidates.csv').open()));ti={(r['pair'],r['candidate']):r for r in training if r['fold']=='0'};assert len(ti)==60
same=lambda a,b:np.testing.assert_array_equal(a,b)
near=lambda a,b:np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-9)


def external_profile(p,command,mech,tau):
 n=len(command);r=np.zeros(n);qe=np.ones(n);qi=np.ones(n);h=np.zeros(n);dt=p.dt_s
 if tau==0:r[:]=command
 for k in range(n-1):
  rm=command[k] if tau==0 else command[k]+(r[k]-command[k])*np.exp(-dt/(2*tau))
  le=(1+mech.exc_u*rm)/mech.exc_tau_s;li=(1+mech.inh_u*rm)/mech.inh_tau_s
  qeinf=1/(1+mech.exc_u*rm);qiinf=1/(1+mech.inh_u*rm);ee=np.exp(-le*dt);ei=np.exp(-li*dt);eh=np.exp(-dt/mech.recruitment_tau_s)
  qe[k+1]=qeinf+(qe[k]-qeinf)*ee;qi[k+1]=qiinf+(qi[k]-qiinf)*ei
  h[k+1]=h[k]*eh+rm*qiinf*(1-eh)+rm*(qi[k]-qiinf)*(ei-eh)/(1-li*mech.recruitment_tau_s)
  if tau>0:r[k+1]=command[k]+(r[k]-command[k])*np.exp(-dt/tau)
 return dict(stimulus=command,rise=r,q_exc=qe,q_inh=qi,recruitment=h,exc_drive=r*qe,inh_drive=h)


def own_counts(d,p,starts):
 n=int(d['n_observed']);area=d['observed_area'];answer=np.zeros((24,n),int);observed=d['spike_unit']<n
 for a,start in enumerate(starts):
  begin=round((float(start)-p.start_s)/p.dt_s);end=begin+round(.1/p.dt_s)
  take=observed&(d['spike_step']>=begin)&(d['spike_step']<end)
  idx=np.flatnonzero(take);idx=idx[area[d['spike_unit'][idx]]==a]
  np.add.at(answer,(d['spike_trial'][idx],d['spike_unit'][idx]),1)
 return answer


def causal_prefix(d,other,p,stop):
 bound=round((float(stop)-p.start_s)/p.dt_s);take=d['spike_step']<bound;ref=other['spike_step']<bound
 for name in ('spike_step','spike_time_s','spike_trial','spike_unit','spike_pre_reset_mv'):same(d[name][take],other[name][ref])
 same(d['trace_times_s'],other['trace_times_s']);time=np.rint((d['trace_times_s']-p.start_s)/p.dt_s).astype(int)<bound
 for name in (*pulse.PHYSICAL_TRACE_KEYS,*(name for name,_ in pulse.PROFILE_KEYS)):same(d[name][time],other[name][time])


def conductance_oracle(d,p,weights,tau):
 """Analytic trace/final conductance from each raw spike+channel arrival."""
 n=len(d['network_area']);nsteps=round((p.end_s-p.start_s)/p.dt_s);trace=np.rint((d['trace_times_s']-p.start_s)/p.dt_s).astype(int)
 ntrials=int(d['n_trials']);trace_value=np.zeros((len(trace),n));final=np.zeros((ntrials,n));center=nsteps/2.
 for channel,delay_s in enumerate(d['channel_delays_s']):
  matrix=weights[channel]
  if not matrix.any():continue
  delay=round(delay_s/p.dt_s);arrive=d['spike_step']+delay;valid=arrive<nsteps
  # All-trial final value, after the final integration decay; no new arrivals
  # are applied at finalstate because no STARTloop is run there.
  source=np.zeros((ntrials,n));np.add.at(source,(d['spike_trial'][valid],d['spike_unit'][valid]),np.exp(-(nsteps-arrive[valid])*p.dt_s/tau));final+=source@matrix.T
  sources=np.flatnonzero(matrix.any(0));filtered=np.zeros((len(trace),len(sources)))
  for col,unit in enumerate(sources):
   times=np.sort(arrive[valid&(d['spike_trial']==0)&(d['spike_unit']==unit)])
   if not len(times):continue
   cumulative=np.r_[0.,np.cumsum(np.exp((times-center)*p.dt_s/tau))]
   boundary=np.searchsorted(times,np.minimum(trace,nsteps-1),side='right')
   filtered[:,col]=cumulative[boundary]*np.exp(-(trace-center)*p.dt_s/tau)
  trace_value+=filtered@matrix[:,sources].T
 return trace_value,final


events=0;observed_events=0;psth_recounts=0;prefixes=0;graphs=0;minimum=100000;state_rows=0;delivered_checks=0
for pair_index,names in enumerate(pulse.PAIRS):
 tag='_'.join(names);pair='/'.join(names);filename=f'{tag}_fold0_fit.npz';f=pulse.load_fit(pulse.FIT_DIR/filename,parent['output_fit_sha256'][filename])
 for fi,family in enumerate(pulse.engine.FAMILIES):
  index=int(f['family_winner_indices'][fi]);candidate=str(f['candidate_names'][index]);strength=float(f['candidate_strength_ns'][index])
  assert str(f['candidate_families'][index])==family
  for graph in range(2):
   draws={}
   for case in ('blank','first_only_100ms','paired_gap50ms','paired_gap150ms','paired_gap300ms','continuous_200ms'):
    with np.load(root/f'{tag}_fold0_{family}_graph{graph}_{case}.npz',allow_pickle=False) as z:draws[case]={k:z[k] for k in z.files}
   first=draws['first_only_100ms'];blank=draws['blank'];p=pulse.lif.Parameters(**json.loads(first['parameters_json'].item()));nobs=int(first['n_observed']);area=first['observed_area'];n=len(first['network_area']);arrivals=first['regional_arrival_s'];taus=first['regional_rise_tau_s'];mech=pulse.engine.combined.Mechanism(**json.loads(first['mechanism_json'].item()))
   assert n==nobs+20 and nobs==sum(pulse.OBSERVED_COUNTS[pair_index]) and tuple(sum(area==a) for a in (0,1))==pulse.OBSERVED_COUNTS[pair_index]
   assert p.start_s==-1.25 and p.end_s==.9 and p.dt_s==.0002
   assert asdict(p)==asdict(replace(pulse.lif.Parameters(**json.loads(f['parameters_json'].item())),end_s=.9))
   parent_net=pulse.lif.build_network(*pulse.OBSERVED_COUNTS[pair_index],p,seed=int(f['test_graph_seeds'][graph]));potential=pulse.engine.build_network(parent_net,p,hidden_currents=f['parent_regional_parameters']);network=pulse.engine.configure(potential,f['all_parameters'][index],family,strength)
   for name in ('inhibitory','readout_indices','hidden_pool_indices','weights_exc_ns','weights_inh_ns','active_weights_exc_ns','active_weights_inh_ns','channel_names','channel_delays_s','baseline_current_pa','visual_current_exc_pa','visual_current_inh_pa'):same(first[name],network[name])
   same(first['network_area'],network['area']);same(first['hidden_currents'],f['parent_regional_parameters']);same(first['candidate_current_parameters'],f['all_parameters'][index]);same(first['network_area'],f['test_network_area'][graph]);same(first['inhibitory'],f['test_network_inhibitory'][graph]);same(first['readout_indices'],np.arange(nobs))
   cross=area[:,None]!=area[None,:];assert not first['active_weights_exc_ns'][:,:nobs,:nobs][:,cross].any();assert not first['active_weights_inh_ns'][:,:nobs,:nobs][:,cross].any()
   graphs+=1;fc=own_counts(first,p,arrivals);bc=own_counts(blank,p,arrivals);ev=fc-bc
   for case,d in draws.items():
    assert d['candidate'].item()==candidate and int(d['candidate_index'])==index and float(d['strength_ns'])==strength and int(d['n_trials'])==24
    assert int(d['simulation_seed'])==p.seed+17000000+100*pair_index+graph and int(d['global_selected_candidate_index'])==int(f['selected_candidate_index'])
    assert bool(d['family_no_eligible_candidate'])==bool(f['family_no_eligible_candidate'][fi])
    same(d['spike_time_s'],p.start_s+d['spike_step']*p.dt_s)
    assert np.all((d['spike_trial']>=0)&(d['spike_trial']<24)) and np.all((d['spike_unit']>=0)&(d['spike_unit']<n)) and np.all((d['spike_step']>=1)&(d['spike_step']<=round((p.end_s-p.start_s)/p.dt_s)))
    assert np.isfinite(d['spike_pre_reset_mv']).all() and np.all(d['spike_pre_reset_mv']>=p.threshold_mv)
    for tr in range(24):
     for un in range(n):
      steps=d['spike_step'][(d['spike_trial']==tr)&(d['spike_unit']==un)]
      if len(steps)>1:minimum=min(minimum,int(np.diff(steps).min()))
    events+=len(d['spike_step']);observed_events+=int(sum(d['spike_unit']<nobs))
    begin=round((-.25-p.start_s)/p.dt_s);stop=round((.9-p.start_s)/p.dt_s);width=round(.01/p.dt_s);mask=(d['spike_unit']<nobs)&(d['spike_step']>=begin)&(d['spike_step']<stop);counts=np.zeros((24,115,nobs),np.int16)
    np.add.at(counts,(d['spike_trial'][mask],(d['spike_step'][mask]-begin)//width,d['spike_unit'][mask]),1);same(counts,d['counts10ms']);near(counts.mean(0)/.01,d['unit_psth_hz']);near(d['area_psth_hz'],np.column_stack([d['unit_psth_hz'][:,area==a].mean(1) for a in (0,1)]));psth_recounts+=1
    same(fc,d['first_only_window_counts']);same(bc,d['blank_first_window_counts']);same(ev,d['first_evoked_counts'])
    flags=json.loads(d['fitting_flags_json'].item());training_row=ti[pair,candidate]
    for name,value in flags.items():assert training_row[name.removeprefix('fit_')]==value
    pulses=json.loads(d['input_pulses_by_area_json'].item());bounds=json.loads(d['input_step_bounds_by_area_json'].item());declared=json.loads(d['declared_input_pulses_by_area_json'].item());trace_steps=np.rint((d['trace_times_s']-p.start_s)/p.dt_s).astype(int);profiles=[]
    for a,aname in enumerate(('CIP','V3A')):
     command=np.zeros(round((p.end_s-p.start_s)/p.dt_s)+1)
     for (on,duration),(left,right) in zip(pulses[a],bounds[a]):command[left:right]+=1.;near(on,p.start_s+left*p.dt_s);near(duration,(right-left)*p.dt_s)
     near(pulses[a],declared[a]);same(command,pulse.lif.pulse_envelope(p.start_s+np.arange(len(command))*p.dt_s,tuple(map(tuple,pulses[a]))))
     oracle=external_profile(p,command,mech,float(taus[a]));profiles.append(oracle)
     for saved,key_ in pulse.PROFILE_KEYS:np.testing.assert_allclose(d[saved][:,a],oracle[key_][trace_steps],rtol=1e-6,atol=1e-7)
     for key_ in ('rise','q_exc','q_inh','recruitment'):near(d['input_final_'+key_][a],oracle[key_][-1])
     values=np.array([oracle[key_][:-1].sum()*p.dt_s for key_ in ('stimulus','rise','exc_drive','inh_drive')]);near(values,d['input_integrals_s'][a]);ir=ii[pair,family,graph,case,aname]
     for key_,value in zip(('stimulus','rise','exc_drive','inh_drive'),values):near(float(ir[f'input_integral_{key_}_s']),value)
    values=d['input_integrals_s'];source=np.r_[area,np.repeat([0,1,-1,-1,2],4)];e=np.r_[values[:,2],values[:,2].mean(),0.];i=np.r_[values[:,3],values[:,3].mean(),0.];charge=np.where(d['inhibitory'],d['visual_current_inh_pa']*i[source],d['visual_current_exc_pa']*e[source]);near(charge,d['visual_current_integral_pa_s'])
    for a,aname in enumerate(('CIP','V3A')):near(float(ii[pair,family,graph,case,aname]['mean_observed_visual_current_integral_pa_s']),charge[:nobs][area==a].mean())
    # Full raw-event conductance delivery and each saved channel's observed coverage.
    delivered=np.zeros((10,n));nsteps=round((p.end_s-p.start_s)/p.dt_s)
    for channel,delay_s in enumerate(d['channel_delays_s']):
     if channel>0:
      valid=d['spike_step']+round(delay_s/p.dt_s)<nsteps;source_counts=np.bincount(d['spike_unit'][valid],minlength=n);delivered[channel]=(d['active_weights_exc_ns'][channel]+d['active_weights_inh_ns'][channel])@source_counts
     r=ri[pair,family,graph,case,channel];near(float(r['delivered_conductance_increment_sum_ns']),delivered[channel].sum());near(float(r['delivered_to_observed_ns']),delivered[channel,:nobs].sum());assert int(r['observed_targets_with_positive_arrivals'])==np.count_nonzero(delivered[channel,:nobs]>0)
    near(delivered,d['delivered_conductance_ns']);delivered_checks+=1
    for weights,tracekey,finalkey,tau in ((d['active_weights_exc_ns'],'g_exc_trace_ns','final_g_exc_ns',p.exc_tau_s),(d['active_weights_inh_ns'],'g_inh_trace_ns','final_g_inh_ns',p.inh_tau_s)):
     g,final=conductance_oracle(d,p,weights,tau);np.testing.assert_allclose(g,d[tracekey],rtol=1e-6,atol=2e-5);near(final,d[finalkey])
    eventtimes=p.start_s+d['spike_step']*p.dt_s;final_w=np.zeros((24,n));np.add.at(final_w,(d['spike_trial'],d['spike_unit']),mech.adaptation_jump_pa*np.exp(-(p.end_s-eventtimes)/mech.adaptation_tau_s));near(final_w,d['final_adaptation_pa'])
    for un in range(n):
     oracle=np.zeros_like(d['trace_times_s'])
     for t in eventtimes[(d['spike_trial']==0)&(d['spike_unit']==un)]:
      mask=d['trace_times_s']>=t-1e-12;oracle[mask]+=mech.adaptation_jump_pa*np.exp(-(d['trace_times_s'][mask]-t)/mech.adaptation_tau_s)
     np.testing.assert_allclose(oracle,d['adaptation_trace_pa'][:,un],rtol=1e-6,atol=2e-5)
    state_rows+=1;causal_prefix(d,blank,p,float(min(arrivals)));prefixes+=1
    if not np.isnan(float(d['gap_s'])):
     starts=arrivals+.1+float(d['gap_s']);second=own_counts(d,p,starts);late=own_counts(first,p,starts);inc=second-late;same(second,d['second_window_counts']);same(late,d['first_only_second_window_counts']);same(inc,d['second_increment_counts']);causal_prefix(d,draws['first_only_100ms'],p,float(min(starts)));prefixes+=1
     for a,aname in enumerate(('CIP','V3A')):
      r=ai[pair,family,graph,case,aname];x=float(ev[:,area==a].sum()/(24*sum(area==a)));y=float(inc[:,area==a].sum()/(24*sum(area==a)));near(float(r['first_evoked_mean_count']),x);near(float(r['second_increment_mean_count']),y);near(float(r['second_minus_first_evoked_mean_count']),y-x);near(float(r['arrival_s']),arrivals[a]);near(float(r['second_window_start_s']),starts[a]);assert (r['ratio_defined']=='True')==(x>0)
      if x>0:near(float(r['second_over_first']),y/x)
      else:assert r['second_over_first']==''
      assert (r['fit_family_no_eligible_candidate']=='True')==bool(f['family_no_eligible_candidate'][fi]);assert (r['fit_global_selected']=='True')==(index==int(f['selected_candidate_index']))
      for name,value in flags.items():assert r[name]==value
     for un,label in enumerate(d['labels'][:nobs]):
      r=ui[pair,family,graph,case,str(label)];x=float(ev[:,un].mean());y=float(inc[:,un].mean());near(float(r['first_evoked_mean_count']),x);near(float(r['second_increment_mean_count']),y);assert (r['ratio_defined']=='True')==(x>0)
      if x>0:near(float(r['second_over_first']),y/x)
      else:assert r['second_over_first']==''
assert minimum>=11 and prefixes==576 and graphs==64 and state_rows==384 and delivered_checks==384
summary=[]
for family in pulse.engine.FAMILIES:
 for gap in pulse.GAPS_S:
  rows=[r for r in arows if r['family']==family and np.isclose(float(r['gap_s']),gap)];x=float(np.mean([float(r['first_evoked_mean_count']) for r in rows]));y=float(np.mean([float(r['second_increment_mean_count']) for r in rows]));summary.append(dict(mechanism=family,gap_s=gap,area_graph_rows=len(rows),first_evoked_mean_count=x,second_increment_mean_count=y,pooled_area_mean_ratio=y/x if x>0 else None))
report=dict(status='PASS',simulations=384,raw_all_cell_spike_events=events,raw_observed_spike_events=observed_events,raw_hidden_spike_events=events-observed_events,observed_psth_recounts=psth_recounts,area_rows=384,unit_rows=3648,full_network_causal_prefixes=prefixes,exact_graph_current_reconstructions=graphs,raw_event_conductance_and_adaptation_state_checks=state_rows,delivered_route_reconstructions=delivered_checks,minimum_observed_all_cell_isi_steps=minimum,dt_s=.0002,
 all_main_and_raw_archive_and_output_hashes_pass=True,hidden_spikes_excluded_from_observed_metrics=True,external_vector_state_and_visual_current_integrals_verified=True,all_trial_final_conductance_and_adaptation_from_raw_spikes=True,guard_and_family_fallback_flags_preserved=True,
 interpretation='Actual autonomous observed+hidden network counterfactuals. Own-area response windows; coupled prefix only before earliest input difference. Delivered nS is sum of arriving increments, not charge. No measured biological PPR validation.',summary=summary,script_sha256=m['script_sha256'],audit_source_sha256=sha(__file__))
(root/'raw_validation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');pulse.write(root/'pooled_area_pulse_summary.csv',summary);print(json.dumps(report,indent=2))
