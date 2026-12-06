"""384 autonomous full observed/hidden cross-area pulse counterfactuals.

Each of eight families reuses its fold0 TRAIN-selected strength and calibrated
observed currents. No pulse refit/selection and no real paired-pulse validation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
import csv,json,time
from pathlib import Path

import numpy as np

import mechanistic_crossarea_experiment as experiment
import mechanistic_regional_pulses as regional_pulses
engine=experiment.engine
regional=engine.regional
lif=engine.lif
FIT_DIR=experiment.OUT
OUT=lif.ROOT/'results/mechanistic_crossarea_pulses'
PAIRS=regional_pulses.PAIRS
OBSERVED_COUNTS=regional_pulses.OBSERVED_COUNTS
TRIALS=24
GAPS_S=regional_pulses.GAPS_S
PHYSICAL_TRACE_KEYS=regional_pulses.PHYSICAL_TRACE_KEYS
PROFILE_KEYS=regional_pulses.PROFILE_KEYS
sha=regional_pulses.sha
write=regional_pulses.write


def read_flags(path):
    rows=list(csv.DictReader(Path(path).open()));answer={}
    for row in rows:
        if int(row['fold'])!=0:continue
        key=(row['pair'],row['candidate'])
        assert key not in answer
        answer[key]={f'fit_{key}':value for key,value in row.items() if key not in ('pair','fold','family','candidate')}
    assert len(answer)==60
    return answer


def load_fit(path,digest):
    assert sha(path)==digest
    fields=('pair','fold','parameters_json','area','readout_indices','parent_regional_parameters',
        'arrival_s','rise_tau_s','mechanism_json','candidate_names','candidate_families',
        'candidate_strength_ns','all_parameters','family_winner_indices','family_no_eligible_candidate',
        'selected_candidate_index','train_graph_seeds','test_graph_seeds','test_seeds',
        'test_network_inhibitory','test_network_weights_exc_ns','test_network_weights_inh_ns',
        'test_network_area','test_network_hidden_pool_indices','archive_paths','archive_sha256')
    with np.load(path,allow_pickle=False) as z:return {key:z[key].copy() for key in fields}


def reconstruct(f,graph,index):
    p=lif.Parameters(**json.loads(f['parameters_json'].item()))
    assert p.dt_s==.0002 and p.start_s==-1.25 and p.end_s==.5
    p=replace(p,end_s=.9);nobs=len(f['area']);sizes=tuple(int(sum(f['area']==a)) for a in (0,1))
    seed=int(f['test_graph_seeds'][graph]);assert seed not in f['train_graph_seeds']
    parent=lif.build_network(*sizes,p,seed=seed)
    network=engine.build_network(parent,p,seed=seed,hidden_currents=f['parent_regional_parameters'])
    assert network['n_observed']==nobs and len(network['area'])==nobs+20
    np.testing.assert_array_equal(network['readout_indices'],f['readout_indices'])
    np.testing.assert_array_equal(network['hidden_pool_indices'],f['test_network_hidden_pool_indices'][graph])
    np.testing.assert_array_equal(network['area'],f['test_network_area'][graph])
    np.testing.assert_array_equal(network['observed_area'],f['area'])
    np.testing.assert_array_equal(network['inhibitory'],f['test_network_inhibitory'][graph])
    for key in ('weights_exc_ns','weights_inh_ns'):np.testing.assert_array_equal(network[key],f['test_network_'+key][graph])
    np.testing.assert_array_equal(network['readout_indices'],np.arange(nobs))
    family=str(f['candidate_families'][index]);strength=float(f['candidate_strength_ns'][index])
    assert (family,strength)==experiment.CANDIDATES[index]
    network=engine.configure(network,f['all_parameters'][index],family,strength)
    # Keep every observed local edge and forbid claimed recorded-unit cross edges.
    cross=network['observed_area'][:,None]!=network['observed_area'][None,:]
    for key in ('active_weights_exc_ns','active_weights_inh_ns'):assert not network[key][:,:nobs,:nobs][:,cross].any()
    return p,network


def full_prefix(result,reference,p,stop_s):
    """Coupled circuits share prefixes only before the EARLIEST changed input."""
    stop=round((float(stop_s)-p.start_s)/p.dt_s)
    for key in ('spike_step','spike_time_s','spike_trial','spike_unit','spike_pre_reset_mv'):
        np.testing.assert_array_equal(result[key][result['spike_step']<stop],reference[key][reference['spike_step']<stop])
    np.testing.assert_array_equal(result['trace_times_s'],reference['trace_times_s'])
    take=np.rint((result['trace_times_s']-p.start_s)/p.dt_s).astype(int)<stop
    for key in (*PHYSICAL_TRACE_KEYS,*(name for name,_ in PROFILE_KEYS)):
        np.testing.assert_array_equal(result[key][take],reference[key][take])


def delivered_oracle(result,p,network):
    """Total arriving conductance increments, not charge/current integrals.

    Diagnostic channel0 is intentionally zero in the engine; other channels
    include all observed/hidden cells and full burn-in, summed over all trials.
    A step-end spike stamped s arrives in START loop s+delay, if<final loopstop.
    """
    n=len(network['area']);nsteps=round((p.end_s-p.start_s)/p.dt_s)
    delays=np.rint(network['channel_delays_s']/p.dt_s).astype(int)
    answer=np.zeros((len(delays),n))
    for channel,delay in enumerate(delays):
        if channel==0:continue
        take=result['spike_step']+delay<nsteps
        counts=np.bincount(result['spike_unit'][take],minlength=n)
        answer[channel]=(network['active_weights_exc_ns'][channel]+network['active_weights_inh_ns'][channel])@counts
    return answer


def input_integrals(result,p,case,mechanism,taus,network):
    profile=regional.vector_profiles(p,case['pulses_by_area'],mechanism,tuple(map(float,taus)))
    steps=np.rint((result['trace_times_s']-p.start_s)/p.dt_s).astype(int)
    for saved,key in PROFILE_KEYS:np.testing.assert_allclose(result[saved],profile[key][steps],rtol=1e-6,atol=1e-7)
    values=np.array([[profile[key][:-1,a].sum()*p.dt_s for key in ('stimulus','rise','exc_drive','inh_drive')] for a in (0,1)])
    # Projectors follow own-area drive, relay pools have zero direct visual
    # input, common pool follows the mean of the TWO effective drive profiles.
    nobs=network['n_observed'];source=np.r_[network['observed_area'],np.repeat([0,1,-1,-1,2],4)]
    e=np.r_[values[:,2],values[:,2].mean(),0.];i=np.r_[values[:,3],values[:,3].mean(),0.]
    charge=np.where(network['inhibitory'],network['visual_current_inh_pa']*i[source],network['visual_current_exc_pa']*e[source])
    return values,charge,{f'input_final_{key}':profile[key][-1] for key in ('rise','q_exc','q_inh','recruitment')}


def process(job):
    pair_index,fit_dir,out,digest,flags=job;names=PAIRS[pair_index];tag='_'.join(names);pair='/'.join(names)
    filename=f'{tag}_fold0_fit.npz';f=load_fit(fit_dir/filename,digest)
    assert f['pair'].item()==pair and int(f['fold'])==0
    area=f['area'];assert tuple(int(sum(area==a)) for a in (0,1))==OBSERVED_COUNTS[pair_index]
    arrivals=f['arrival_s'];taus=f['rise_tau_s'];mechanism=engine.combined.Mechanism(**json.loads(f['mechanism_json'].item()))
    assert arrivals.shape==taus.shape==(2,)
    rows=[];units=[];psths=[];files=[];prefix=[];integral_rows=[];route_rows=[]
    started=time.monotonic()
    for family_index,family in enumerate(engine.FAMILIES):
        index=int(f['family_winner_indices'][family_index]);name=str(f['candidate_names'][index]);strength=float(f['candidate_strength_ns'][index])
        assert family==str(f['candidate_families'][index])
        for graph in range(2):
            p,network=reconstruct(f,graph,index);nobs=network['n_observed'];seed=int(p.seed)+17000000+100*pair_index+graph
            assert seed not in f['test_seeds'];cases=regional_pulses.schedules(p,arrivals);draws={};observed={}
            context=dict(pair=pair,fold=0,mechanism=family,family=family,candidate=name,candidate_index=index,strength_ns=strength,
                graph_index=graph,graph_seed=int(f['test_graph_seeds'][graph]),simulation_seed=seed,n_trials=TRIALS,n_observed=nobs,n_hidden=20,
                fit_family_no_eligible_candidate=bool(f['family_no_eligible_candidate'][family_index]),fit_global_selected=index==int(f['selected_candidate_index']),**flags[pair,name])
            for case in cases:
                result=engine.simulate(network,p,case['pulses_by_area'],TRIALS,seed,mechanism,taus)
                regional_pulses.rise_controls.check_adaptation_from_spikes(result,p,mechanism)
                np.testing.assert_allclose(result['delivered_conductance_ns'],delivered_oracle(result,p,network),rtol=1e-11,atol=1e-8)
                draws[case['case']]=result;observed[case['case']]=engine.observed_result(result,network)
            first=observed['first_only_100ms'];blank=observed['blank']
            fc=regional_pulses.area_window_counts(first,p,area,arrivals);bc=regional_pulses.area_window_counts(blank,p,area,arrivals);ev=fc.astype(float)-bc
            for case in cases:
                result=draws[case['case']];readout=observed[case['case']]
                full_prefix(result,draws['blank'],p,float(min(arrivals)))
                prefix.append(dict(context,case=case['case'],prefix='before_earliest_first',stop_s=float(min(arrivals)),full_observed_hidden_events_states_exact=True))
                if case['gap_s'] is not None:
                    starts=np.asarray(case['second_arrival_by_area']);full_prefix(result,draws['first_only_100ms'],p,float(min(starts)))
                    prefix.append(dict(context,case=case['case'],prefix='before_earliest_second',stop_s=float(min(starts)),full_observed_hidden_events_states_exact=True))
                    second=regional_pulses.area_window_counts(readout,p,area,starts);late=regional_pulses.area_window_counts(first,p,area,starts);inc=second.astype(float)-late
                    for a,aname in enumerate(('CIP','V3A')):
                        info=dict(context,case=case['case'],gap_s=case['gap_s'],arrival_s=float(arrivals[a]),rise_tau_s=float(taus[a]),
                            first_window_start_s=float(arrivals[a]),first_window_end_s=float(arrivals[a]+.1),second_window_start_s=float(starts[a]),second_window_end_s=float(starts[a]+.1))
                        ar,ur=regional_pulses.rise_controls.response_rows(ev,inc,area,network['labels'][:nobs],info)
                        rows.extend(row for row in ar if row['area']==aname);units.extend(row for row in ur if row['area']==aname)
                else:second=np.empty((0,nobs),int);late=np.empty_like(second);inc=np.empty_like(second,dtype=float)
                counts=regional_pulses.rise_controls.binned_counts(readout,p,nobs);unit_curve=counts.mean(0)/.01;centers=-.25+(np.arange(counts.shape[1])+.5)*.01
                area_curve=np.column_stack([unit_curve[:,area==a].mean(1) for a in (0,1)])
                values,charge,final_input=input_integrals(result,p,case,mechanism,taus,network)
                for a,aname in enumerate(('CIP','V3A')):
                    info=dict(context,case=case['case'],area=aname,arrival_s=float(arrivals[a]),rise_tau_s=float(taus[a]))
                    psths.extend(dict(info,time_s=float(t),rate_hz=float(rate)) for t,rate in zip(centers,area_curve[:,a]))
                    integral_rows.append(dict(info,input_integral_stimulus_s=float(values[a,0]),input_integral_rise_s=float(values[a,1]),
                        input_integral_exc_drive_s=float(values[a,2]),input_integral_inh_drive_s=float(values[a,3]),
                        mean_observed_visual_current_integral_pa_s=float(charge[:nobs][area==a].mean()),integration_start_s=p.start_s,integration_end_s=p.end_s))
                for channel,channel_name in enumerate(network['channel_names']):
                    delivered=result['delivered_conductance_ns'][channel]
                    route_rows.append(dict(context,case=case['case'],channel=str(channel_name),channel_index=channel,
                        delivered_conductance_increment_sum_ns=float(delivered.sum()),delivered_to_observed_ns=float(delivered[:nobs].sum()),
                        observed_targets_with_positive_arrivals=int(np.count_nonzero(delivered[:nobs]>0)),
                        possible_observed_targets=int(np.count_nonzero((network['active_weights_exc_ns'][channel,:nobs]+network['active_weights_inh_ns'][channel,:nobs]).sum(1)>0)),
                        diagnostic_excludes_observed_local=channel==0))
                output_name=f'{tag}_fold0_{family}_graph{graph}_{case["case"]}.npz'
                np.savez_compressed(out/output_name,**result,**final_input,pair=pair,fold=0,family=family,candidate=name,candidate_index=index,strength_ns=strength,
                    mechanism_json=json.dumps(asdict(mechanism),sort_keys=True),parameters_json=json.dumps(asdict(p),sort_keys=True),
                    graph_index=graph,graph_seed=int(f['test_graph_seeds'][graph]),parent_fit_file=filename,parent_fit_sha256=digest,
                    global_selected_candidate_index=f['selected_candidate_index'],family_no_eligible_candidate=f['family_no_eligible_candidate'][family_index],
                    case=case['case'],gap_s=np.nan if case['gap_s'] is None else case['gap_s'],
                    stimulus_pulses=np.asarray(case['stimulus_pulses']).reshape(-1,2),input_pulses_by_area_json=json.dumps(case['pulses_by_area']),
                    declared_input_pulses_by_area_json=json.dumps(case['declared_by_area']),input_step_bounds_by_area_json=json.dumps(case['step_bounds_by_area']),
                    regional_arrival_s=arrivals,regional_rise_tau_s=taus,input_integral_names=np.asarray(['command','rise','exc_drive','inh_drive']),
                    input_integrals_s=values,visual_current_integral_pa_s=charge,
                    observed_area=area,network_area=network['area'],labels=network['labels'],inhibitory=network['inhibitory'],n_observed=nobs,
                    readout_indices=network['readout_indices'],hidden_pool_indices=network['hidden_pool_indices'],hidden_currents=network['hidden_currents'],
                    candidate_current_parameters=f['all_parameters'][index],weights_exc_ns=network['weights_exc_ns'],weights_inh_ns=network['weights_inh_ns'],
                    active_weights_exc_ns=network['active_weights_exc_ns'],active_weights_inh_ns=network['active_weights_inh_ns'],channel_names=network['channel_names'],channel_delays_s=network['channel_delays_s'],
                    baseline_current_pa=network['baseline_current_pa'],visual_current_exc_pa=network['visual_current_exc_pa'],visual_current_inh_pa=network['visual_current_inh_pa'],
                    fitting_flags_json=json.dumps(flags[pair,name],sort_keys=True),first_only_window_counts=fc,blank_first_window_counts=bc,first_evoked_counts=ev,
                    second_window_counts=second,first_only_second_window_counts=late,second_increment_counts=inc,counts10ms=counts,unit_psth_hz=unit_curve,area_psth_hz=area_curve,psth_centers_s=centers)
                files.append(dict(file=output_name,sha256=sha(out/output_name)))
        print(json.dumps(dict(pair=pair,family=family,elapsed_s=round(time.monotonic()-started,2))),flush=True)
    return dict(area=rows,units=units,psth=psths,files=files,prefix=prefix,integrals=integral_rows,routes=route_rows)


def checks():
    p=replace(lif.Parameters(),dt_s=.001,start_s=-.02,end_s=.11,record_every_n=1,local_delay_s=.002,feedforward_delay_s=.002,feedback_delay_s=.003,noise_sd_pa=20.)
    parent=lif.build_network(2,3,p,seed=315);frozen=np.array([500.,500.,100.,80.,60.,70.]);network=engine.build_network(parent,p,seed=315,hidden_currents=frozen)
    mechanism=engine.combined.MECHANISMS[3];taus=(.005,.010);first=(((0.,.02),),((.005,.02),));paired=(((0.,.02),(.06,.02)),((.005,.02),(.065,.02)))
    for family,strength in (('local',0.),('direct_bidir',2.4),('relay_bidir',2.4),('shared',2.4)):
        net=engine.configure(network,frozen,family,strength)
        a=engine.simulate(net,p,first,2,773,mechanism,taus);b=engine.simulate(net,p,paired,2,773,mechanism,taus)
        assert len(a['spike_step'])>0;full_prefix(a,b,p,.06)
        for result in (a,b):np.testing.assert_allclose(result['delivered_conductance_ns'],delivered_oracle(result,p,net),rtol=1e-12,atol=1e-10)
    # The scoring helpers receive observed_result, so hidden spikes cannot
    # inflate observed counts or be indexed through a shorter area vector.
    readout=engine.observed_result(a,net);assert np.all(readout['spike_unit']<net['n_observed'])
    pp=replace(lif.Parameters(),dt_s=.0002,start_s=-1.25,end_s=.9)
    for left in (.025,.030,.035,.040,.045,.050):
        for right in (.025,.030,.035,.040,.045,.050):assert len(regional_pulses.schedules(pp,(left,right)))==6


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--fit-dir',type=Path,default=FIT_DIR);parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,choices=(1,2),default=2);parser.add_argument('--check-only',action='store_true');args=parser.parse_args();checks()
    if args.check_only:print('Full hidden/observed coupled prefixes, delivered route oracle, fixed observed readout and canonical clocks PASS; no main outcomes read.');return
    mp=args.fit_dir/'manifest.json'
    if not mp.is_file():raise RuntimeError('Completed all16 crossarea main fits required')
    parent=json.loads(mp.read_text());assert parent['script_sha256']==sha(experiment.__file__) and parent['rows']['fits']==16
    expected={f'{"_".join(names)}_fold{fold}_fit.npz' for names in PAIRS for fold in range(4)};assert set(parent['output_fit_sha256'])==expected
    table=args.fit_dir/'training_candidates.csv';paths=[Path(__file__),Path(engine.__file__),Path(experiment.__file__),Path(regional_pulses.__file__),mp,table]
    paths.extend(Path(path) for path in parent['input_sha256']);paths.extend(args.fit_dir/name for name in expected)
    archives={}
    for name in expected:
        fitted=load_fit(args.fit_dir/name,parent['output_fit_sha256'][name])
        archives.update({str(path):str(digest) for path,digest in zip(fitted['archive_paths'],fitted['archive_sha256'])})
    assert len(archives)==240
    expected_archives={str((args.fit_dir/path).resolve()):digest for path,digest in parent['raw_output_sha256'].items()}
    assert {str(Path(path).resolve()):digest for path,digest in archives.items()}==expected_archives
    paths.extend(Path(path) for path in archives)
    paths=list(dict.fromkeys(paths));hashes={str(path):sha(path) for path in paths}
    for path,digest in parent['input_sha256'].items():assert hashes[path]==digest
    for name,digest in parent['output_fit_sha256'].items():assert hashes[str(args.fit_dir/name)]==digest
    for path,digest in archives.items():assert hashes[path]==digest
    flags=read_flags(table);selected=[f'{"_".join(names)}_fold0_fit.npz' for names in PAIRS]
    for name in selected:
        f=load_fit(args.fit_dir/name,parent['output_fit_sha256'][name]);assert len(f['family_winner_indices'])==8
        for index in f['family_winner_indices']:
            for graph in range(2):reconstruct(f,graph,int(index))
    if args.output_dir.exists() and any(args.output_dir.iterdir()):raise ValueError('Output directory must be empty')
    args.output_dir.mkdir(parents=True,exist_ok=True);start=time.monotonic();jobs=[(i,args.fit_dir,args.output_dir,parent['output_fit_sha256'][name],flags) for i,name in enumerate(selected)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(process,jobs))
    else:results=[process(job) for job in jobs]
    for suffix,key in (('area_incremental_response','area'),('unit_incremental_response','units'),('area_psth','psth'),('prefix_checks','prefix'),('input_integrals','integrals'),('delivered_routes','routes')):
        write(args.output_dir/f'{suffix}.csv',[row for result in results for row in result[key]])
    for path,digest in hashes.items():assert sha(path)==digest,path
    files=[entry for result in results for entry in result['files']];assert len(files)==384
    manifest=dict(script_sha256=sha(__file__),input_sha256=hashes,files=files,output_csv_sha256={path.name:sha(path) for path in args.output_dir.glob('*.csv')},families=engine.FAMILIES,
        trials=TRIALS,graphs_per_pair=2,fold=0,elapsed_s=time.monotonic()-start,
        scope='384 actual full observed+20hidden LIF pulse simulations, eightfamilies eachownTRAINselected strength/current, fourpairs twooutergraphs sixschedules24trials. No pulse refitting/selection, no observed biological multipulse validation.',
        readout='All observed+hidden events/states saved. Counts/PSTH/response use fixed observed readout only, normalized area perunit. No real/synthetic unit matching or latent spike leakage.',
        causality='Known unshifted command schedules common to twoareas; ownphysicalarrivals/rise,q/h/w andhiddenstates carry throughOFF/gap. Coupled fullnetwork prefixes only before earliestfirst or earliestsecond input difference, never assumed througheachlaterareaarrival.',
        response='Firstonly−blank andpaired−firstonly in EACHobservedarea ownarrival-relative100mswindow. Signedresponses andnonpositivedenominator undefinedratios retained; ratioofareameans, notmeantrialratios.',
        diagnostics='Independent deliveredincrement oracle fromrawsourceevents+on-gridchannel delay+activeweights. Diagnostic channel0 intentionallyzero; deliveredconductancenS isnotcharge. S/r/E/h andvisualcurrentpA*s integralssaved withoutcompensation.',
        rows=dict(simulations=len(files),area_responses=sum(len(result['area']) for result in results),prefix_checks=sum(len(result['prefix']) for result in results)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status='complete',simulations=384,elapsed_s=manifest['elapsed_s'])),flush=True)


if __name__=='__main__':main()
