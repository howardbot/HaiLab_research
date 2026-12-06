"""Forty-eight actual regional LIF pulse simulations with cached-source audits.

The known unshifted command is common; CIP and V3A use their own physical
arrivals/rise states, TRAIN-selected source currents and response windows.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
import csv,json,time
from pathlib import Path

import numpy as np

import mechanistic_lif_regional as regional
import mechanistic_rise_pulses as rise_controls
import mechanistic_phase_rise_pulses as phase_controls

rise=regional.rise
combined=regional.combined
recruitment=regional.recruitment
lif=regional.lif
FIT_DIR=regional.OUT
OUT=lif.ROOT/'results/mechanistic_regional_pulses'
PAIRS=rise_controls.PAIRS
OBSERVED_COUNTS=rise_controls.OBSERVED_COUNTS
TRIALS=24
ARCHITECTURE='local_only'
WIDTH_S=.100
GAPS_S=rise_controls.GAPS_S
BIN_S=.010
sha=rise_controls.sha
write=rise_controls.write

PHYSICAL_TRACE_KEYS=('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns',
    'current_trace_pa','visual_current_trace_pa','adaptation_trace_pa')
PROFILE_KEYS=(('rise_trace','rise'),('q_exc_trace','q_exc'),('q_inh_trace','q_inh'),
    ('recruitment_trace','recruitment'),('exc_drive_trace','exc_drive'),('inh_drive_trace','inh_drive'))
FINAL_PROFILE_KEYS=(('final_rise','rise'),('final_q_exc','q_exc'),('final_q_inh','q_inh'),('final_recruitment','recruitment'))


def read_npz(path):
    with np.load(path,allow_pickle=False) as z:return {key:z[key].copy() for key in z.files}


def schedules(p,arrivals):
    """Same declared S schedule; area input ON/OFF are exact half-open steps."""
    per_area=[rise_controls.pulse_cases(float(a),p) for a in arrivals]
    answer=[]
    for left,right in zip(*per_area):
        assert left['case']==right['case'] and left['stimulus_pulses']==right['stimulus_pulses']
        answer.append(dict(case=left['case'],gap_s=left['gap_s'],total_on_s=left['total_on_s'],
            stimulus_pulses=left['stimulus_pulses'],pulses_by_area=(left['input_pulses'],right['input_pulses']),
            declared_by_area=(left['declared_input_pulses'],right['declared_input_pulses']),
            step_bounds_by_area=(left['input_step_bounds'],right['input_step_bounds']),
            second_arrival_by_area=(left['second_arrival_s'],right['second_arrival_s'])))
    return answer


def area_window_counts(result,p,area,starts):
    """A unit is counted in its own area's arrival-relative half-open window."""
    counts=np.zeros((int(result['n_trials']),len(area)),dtype=np.int32)
    for a,start in enumerate(starts):
        all_units=rise_controls.window_counts(result,p,len(area),float(start),float(start)+WIDTH_S)
        counts[:,area==a]=all_units[:,area==a]
    return counts


def area_prefix(result,reference,p,area,a,stop):
    bound=round((float(stop)-p.start_s)/p.dt_s)
    mask=(area[result['spike_unit']]==a)&(result['spike_step']<bound)
    other=(area[reference['spike_unit']]==a)&(reference['spike_step']<bound)
    for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
        np.testing.assert_array_equal(result[key][mask],reference[key][other])
    np.testing.assert_array_equal(result['trace_times_s'],reference['trace_times_s'])
    take=np.rint((result['trace_times_s']-p.start_s)/p.dt_s).astype(np.int64)<bound
    for key in PHYSICAL_TRACE_KEYS:
        np.testing.assert_array_equal(result[key][take][:,area==a],reference[key][take][:,area==a])
    for key,_ in PROFILE_KEYS:
        np.testing.assert_array_equal(result[key][take,a],reference[key][take,a])


def compare_source_area(result,source,area,a):
    """Compare actual membrane-generated output to the full-N source replay."""
    mask=area[result['spike_unit']]==a;other=area[source['spike_unit']]==a
    for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
        np.testing.assert_array_equal(result[key][mask],source[key][other])
    np.testing.assert_array_equal(result['trace_times_s'],source['trace_times_s'])
    for key in PHYSICAL_TRACE_KEYS:
        np.testing.assert_array_equal(result[key][:,area==a],source[key][:,area==a])
    for key,_ in PROFILE_KEYS:
        np.testing.assert_array_equal(result[key][:,a],source[key])
    for key,_ in FINAL_PROFILE_KEYS:
        np.testing.assert_array_equal(result[key][a],source[key])
    for key in ('final_voltage_mv','final_g_exc_ns','final_g_inh_ns','final_adaptation_pa'):
        np.testing.assert_array_equal(result[key][:,area==a],source[key][:,area==a])


def check_profile(result,p,case,mechanism,taus,network):
    profile=regional.vector_profiles(p,case['pulses_by_area'],mechanism,tuple(map(float,taus)))
    steps=np.rint((result['trace_times_s']-p.start_s)/p.dt_s).astype(np.int64)
    for saved,key in PROFILE_KEYS:
        np.testing.assert_allclose(result[saved],profile[key][steps],rtol=1e-6,atol=1e-7)
    for saved,key in FINAL_PROFILE_KEYS:np.testing.assert_array_equal(result[saved],profile[key][-1])
    integrals=np.array([[np.sum(profile[key][:-1,a])*p.dt_s for key in ('stimulus','rise','exc_drive','inh_drive')] for a in (0,1)])
    current=np.where(network['inhibitory'],network['visual_current_inh_pa']*integrals[network['area'],3],
                     network['visual_current_exc_pa']*integrals[network['area'],2])
    return integrals,current


def source_file(names,source_index,graph,case):
    directory=rise_controls.OUT if source_index<3 else phase_controls.OUT
    model=regional.phase.MODEL_NAMES[source_index]
    return directory/f'{"_".join(names)}_fold0_{model}_graph{graph}_{case}.npz'


def read_flags(path):
    rows=list(csv.DictReader(Path(path).open()));answer={}
    for row in rows:
        if int(row['fold'])!=0:continue
        a=int(row['area_index']);key=(row['pair'],a,int(row['source_index']))
        assert key not in answer
        answer[key]={f'fit_{name}':value for name,value in row.items() if name not in ('pair','fold','family','area_index','area_name','source_index','source_name')}
    assert len(answer)==40
    return answer


def load_fit(path,digest):
    assert sha(path)==digest
    return read_npz(path)


def reconstruct(f,graph):
    p=lif.Parameters(**json.loads(f['parameters_json'].item()))
    assert p.dt_s==.0002 and p.start_s==-1.25 and p.end_s==.5
    p=replace(p,end_s=.9)
    area=f['area'];sizes=tuple(int(sum(area==a)) for a in (0,1));seed=int(f['test_graph_seeds'][graph])
    assert seed not in f['train_graph_seeds']
    network=lif.build_network(*sizes,p,seed=seed)
    for key in ('area','readout_indices'):np.testing.assert_array_equal(network[key],f[key])
    np.testing.assert_array_equal(network['inhibitory'],f['test_inhibitory'][graph])
    for key in ('weights_exc_ns','weights_inh_ns'):np.testing.assert_array_equal(network[key],f['test_'+key][graph])
    exc,inh=lif.active_weights(network,ARCHITECTURE)
    for active,key in ((exc,'weights_exc_ns'),(inh,'weights_inh_ns')):
        np.testing.assert_array_equal(active[0],network[key][0]);assert not np.any(active[1:])
    currents=f['regional_parameters'];source=f['source_all_parameters'];indices=f['regional_source_indices']
    np.testing.assert_array_equal(currents,regional.assemble_parameters(source,indices))
    return p,recruitment.current_network(network,currents)


def validate_source_mapping(f,filename,flags):
    source_path=regional.phase.OUT/filename
    assert sha(source_path)==f['parent_phase_rise_fit_sha256'].item()
    source=read_npz(source_path)
    for key in ('area','parameters_json','train_graph_seeds','test_graph_seeds','test_inhibitory',
                'test_weights_exc_ns','test_weights_inh_ns','readout_indices'):
        np.testing.assert_array_equal(f[key],source[key])
    for key,oldkey in (('source_mechanism_names','mechanism_names'),('source_arrival_s','arrival_s'),
                       ('source_rise_tau_s','rise_tau_s'),('source_all_parameters','all_mechanism_parameters')):
        np.testing.assert_array_equal(f[key],source[oldkey])
    indices=f['regional_source_indices'];pair=f['pair'].item()
    np.testing.assert_array_equal(f['regional_arrival_s'],f['source_arrival_s'][indices])
    np.testing.assert_array_equal(f['regional_rise_tau_s'],f['source_rise_tau_s'][indices])
    np.testing.assert_array_equal(f['regional_source_names'],f['source_mechanism_names'][indices])
    for a,index in enumerate(indices):
        assert flags[pair,a,int(index)]['fit_selected']=='True'
        assert flags[pair,a,int(index)]['fit_area_fallback']==str(bool(f['area_fallback'][a]))


def process(job):
    pair_index,fit_dir,out,digest,flags=job;names=PAIRS[pair_index];pair='/'.join(names);tag='_'.join(names)
    filename=f'{tag}_fold0_local_only_fit.npz';f=load_fit(fit_dir/filename,digest)
    assert (f['pair'].item(),int(f['fold']))==(pair,0)
    area=f['area'];assert tuple(int(sum(area==a)) for a in (0,1))==OBSERVED_COUNTS[pair_index]
    indices=f['regional_source_indices'];arrivals=f['regional_arrival_s'];taus=f['regional_rise_tau_s']
    assert indices.shape==arrivals.shape==taus.shape==(2,)
    mechanism_values=json.loads(f['mechanism_json'].item())
    assert len(mechanism_values)==2 and mechanism_values[0]==mechanism_values[1]
    mechanism=combined.Mechanism(**mechanism_values[1])
    rows=[];units=[];psths=[];files=[];prefix=[];source_checks=[];integral_rows=[]
    for graph in range(2):
        p,network=reconstruct(f,graph);seed=int(p.seed)+17000000+100*pair_index+graph
        assert seed not in f['test_seeds'];cases=schedules(p,arrivals);draws={};source_draws={}
        for case in cases:
            result=regional.simulate(network,p,case['pulses_by_area'],TRIALS,seed,mechanism,tuple(map(float,taus)))
            rise_controls.check_adaptation_from_spikes(result,p,mechanism)
            draws[case['case']]=result
            for a in (0,1):
                ref=source_file(names,int(indices[a]),graph,case['case'])
                if ref not in source_draws:source_draws[ref]=read_npz(ref)
                old=source_draws[ref]
                assert int(old['simulation_seed'])==seed and int(old['n_trials'])==TRIALS
                assert float(old['common_arrival_s'])==float(arrivals[a]) and float(old['rise_tau_s'])==float(taus[a])
                np.testing.assert_array_equal(old['area'],area)
                for key in ('weights_exc_ns','weights_inh_ns','inhibitory','readout_indices'):np.testing.assert_array_equal(old[key],network[key])
                for key in ('baseline_current_pa','visual_current_exc_pa','visual_current_inh_pa'):np.testing.assert_array_equal(old[key][area==a],network[key][area==a])
                compare_source_area(result,old,area,a)
                source_checks.append(dict(pair=pair,graph_index=graph,case=case['case'],area=('CIP','V3A')[a],
                    source_index=int(indices[a]),source_name=regional.phase.MODEL_NAMES[indices[a]],source_file=str(ref),
                    source_sha256=sha(ref),full_N_same_rng_source_events_states_exact=True))
        first,blank=draws['first_only_100ms'],draws['blank']
        fc=area_window_counts(first,p,area,arrivals);bc=area_window_counts(blank,p,area,arrivals);ev=fc.astype(float)-bc
        for case in cases:
            result=draws[case['case']]
            for a in (0,1):
                area_prefix(result,blank,p,area,a,arrivals[a])
                prefix.append(dict(pair=pair,graph_index=graph,case=case['case'],area=('CIP','V3A')[a],
                    prefix='before_first',stop_s=float(arrivals[a]),spikes_physical_external_states_exact=True))
            if case['gap_s'] is not None:
                starts=case['second_arrival_by_area'];second=area_window_counts(result,p,area,starts);late=area_window_counts(first,p,area,starts);inc=second.astype(float)-late
                for a in (0,1):
                    area_prefix(result,first,p,area,a,starts[a])
                    prefix.append(dict(pair=pair,graph_index=graph,case=case['case'],area=('CIP','V3A')[a],
                        prefix='before_second',stop_s=float(starts[a]),spikes_physical_external_states_exact=True))
                    context=dict(pair=pair,family=ARCHITECTURE,fold=0,mechanism='regional',physical_mechanism=mechanism.name,
                        graph_index=graph,graph_seed=int(f['test_graph_seeds'][graph]),simulation_seed=seed,n_trials=TRIALS,
                        source_index=int(indices[a]),source_name=regional.phase.MODEL_NAMES[indices[a]],arrival_s=float(arrivals[a]),rise_tau_s=float(taus[a]),
                        case=case['case'],gap_s=case['gap_s'],first_window_start_s=float(arrivals[a]),first_window_end_s=float(arrivals[a]+WIDTH_S),
                        second_window_start_s=float(starts[a]),second_window_end_s=float(starts[a]+WIDTH_S),**flags[pair,a,int(indices[a])])
                    ar,ur=rise_controls.response_rows(ev,inc,area,network['labels'],context)
                    rows.extend(row for row in ar if row['area']==('CIP','V3A')[a]);units.extend(row for row in ur if row['area']==('CIP','V3A')[a])
            else:second=np.empty((0,len(area)),int);late=np.empty_like(second);inc=np.empty_like(second,dtype=float)
            counts=rise_controls.binned_counts(result,p,len(area));unit_curve=counts.mean(0)/BIN_S
            centers=-.25+(np.arange(counts.shape[1])+.5)*BIN_S
            area_curve=np.column_stack([unit_curve[:,area==a].mean(1) for a in (0,1)])
            integrals,charge=check_profile(result,p,case,mechanism,taus,network)
            for a,aname in enumerate(('CIP','V3A')):
                context=dict(pair=pair,family=ARCHITECTURE,fold=0,mechanism='regional',graph_index=graph,case=case['case'],area=aname,
                    source_index=int(indices[a]),source_name=regional.phase.MODEL_NAMES[indices[a]],arrival_s=float(arrivals[a]),rise_tau_s=float(taus[a]),**flags[pair,a,int(indices[a])])
                psths.extend(dict(context,time_s=float(t),rate_hz=float(rate)) for t,rate in zip(centers,area_curve[:,a]))
                integral_rows.append(dict(context,input_integral_stimulus_s=float(integrals[a,0]),input_integral_rise_s=float(integrals[a,1]),
                    input_integral_exc_drive_s=float(integrals[a,2]),input_integral_inh_drive_s=float(integrals[a,3]),
                    mean_visual_current_integral_pa_s=float(charge[area==a].mean()),integration_start_s=p.start_s,integration_end_s=p.end_s))
            name=f'{tag}_fold0_regional_graph{graph}_{case["case"]}.npz'
            np.savez_compressed(out/name,**result,pair=pair,fold=0,family=ARCHITECTURE,mechanism='regional',mechanism_json=json.dumps(asdict(mechanism),sort_keys=True),
                graph_index=graph,graph_seed=int(f['test_graph_seeds'][graph]),case=case['case'],gap_s=np.nan if case['gap_s'] is None else case['gap_s'],
                parameters_json=json.dumps(asdict(p),sort_keys=True),parent_fit_file=filename,parent_fit_sha256=digest,
                source_indices=indices,source_names=np.asarray([regional.phase.MODEL_NAMES[index] for index in indices]),
                regional_arrival_s=arrivals,regional_rise_tau_s=taus,regional_parameters=f['regional_parameters'],source_parameters=f['source_all_parameters'],
                fitting_flags_json=json.dumps({('CIP','V3A')[a]:flags[pair,a,int(indices[a])] for a in (0,1)},sort_keys=True),
                stimulus_pulses=np.asarray(case['stimulus_pulses']).reshape(-1,2),input_pulses_by_area_json=json.dumps(case['pulses_by_area']),
                declared_input_pulses_by_area_json=json.dumps(case['declared_by_area']),input_step_bounds_by_area_json=json.dumps(case['step_bounds_by_area']),
                input_integral_names=np.asarray(['command','rise','exc_drive','inh_drive']),input_integrals_s=integrals,visual_current_integral_pa_s=charge,
                area=area,labels=network['labels'],inhibitory=network['inhibitory'],readout_indices=network['readout_indices'],
                weights_exc_ns=network['weights_exc_ns'],weights_inh_ns=network['weights_inh_ns'],baseline_current_pa=network['baseline_current_pa'],
                visual_current_exc_pa=network['visual_current_exc_pa'],visual_current_inh_pa=network['visual_current_inh_pa'],
                first_only_window_counts=fc,blank_first_window_counts=bc,first_evoked_counts=ev,second_window_counts=second,
                first_only_second_window_counts=late,second_increment_counts=inc,counts10ms=counts,unit_psth_hz=unit_curve,area_psth_hz=area_curve,psth_centers_s=centers)
            files.append(dict(file=name,sha256=sha(out/name)))
        print(json.dumps(dict(pair=pair,graph=graph,status='regional_source_area_replays_exact')),flush=True)
    return dict(area=rows,units=units,psth=psths,files=files,prefix=prefix,source_checks=source_checks,integrals=integral_rows)


def checks():
    p=replace(lif.Parameters(),dt_s=.001,start_s=-.02,end_s=.1,record_every_n=1,
        local_delay_s=.001,feedforward_delay_s=.002,feedback_delay_s=.003,noise_sd_pa=20.)
    graph=lif.build_network(3,4,p,seed=613);mech=combined.MECHANISMS[3]
    source=np.array([[500.,450.,100.,150.,80.,60.],[450.,500.,60.,80.,150.,100.]])
    indices=np.array([0,1]);arrivals=np.array([0.,.005]);taus=np.array([0.,.005]);current=regional.assemble_parameters(source,indices)
    network=recruitment.current_network(graph,current)
    for pulses in (((0.,.02),),((0.,.02),(.05,.02))):
        shifted=tuple(tuple((on+a,width) for on,width in pulses) for a in arrivals)
        result=regional.simulate(network,p,shifted,2,871,mech,taus)
        for a in (0,1):
            old=rise.simulate(recruitment.current_network(graph,source[a]),p,shifted[a],2,871,mech,float(taus[a]))
            compare_source_area(result,old,graph['area'],a)
    # Every area uses its own integer half-open window; the other area's early
    # events cannot be accidentally counted in a common global window.
    pp=replace(lif.Parameters(),dt_s=.0002,start_s=-1.25,end_s=.9)
    for arrivals in ((.025,.030),(.035,.045),(.050,.025)):
        assert len(schedules(pp,arrivals))==6
    area=np.array([0,1]);starts=np.array([.025,.045]);begin=np.rint((starts-pp.start_s)/pp.dt_s).astype(int)
    result=dict(n_trials=np.array(1),spike_step=np.array([begin[0],begin[0],begin[1],begin[1]+500]),spike_unit=np.array([0,1,1,1]),spike_trial=np.zeros(4,int))
    np.testing.assert_array_equal(area_window_counts(result,pp,area,starts),[[1,1]])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--fit-dir',type=Path,default=FIT_DIR);parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,choices=(1,2),default=2);parser.add_argument('--check-only',action='store_true');args=parser.parse_args();checks()
    if args.check_only:print('Regional full-N source replay, vector states, own-area windows and canonical pulse clocks PASS; no main inputs or pulse outcomes read.');return
    mp=args.fit_dir/'manifest.json'
    if not mp.is_file():raise RuntimeError('Completed regional16-fit manifest required')
    parent=json.loads(mp.read_text());assert parent['script_sha256']==sha(regional.__file__) and parent['rows']['fits']==16
    expected={f'{"_".join(pair)}_fold{fold}_local_only_fit.npz' for pair in PAIRS for fold in range(4)}
    assert set(parent['output_fit_sha256'])==expected
    training=args.fit_dir/'area_training_candidates.csv'
    paths=[Path(__file__),Path(regional.__file__),mp,training]
    paths.extend(Path(path) for path in parent['input_sha256']);paths.extend(args.fit_dir/name for name in expected)
    reference_manifests=[]
    for directory in (rise_controls.OUT,phase_controls.OUT):
        manifest_path=directory/'manifest.json';manifest=json.loads(manifest_path.read_text());reference_manifests.append((directory,manifest))
        assert json.loads((directory/'raw_validation.json').read_text())['status']=='PASS'
        paths.extend((manifest_path,directory/'raw_validation.json',directory/'audit_manifest.json'))
        paths.extend(Path(path) for path in manifest['input_sha256']);paths.extend(directory/entry['file'] for entry in manifest['files'])
        paths.extend(directory/name for name in manifest['output_csv_sha256'])
        # Both completed source-pulse directories are frozen in full, including
        # their audit/report artifacts; no old artifact is rewritten here.
        paths.extend(path for path in sorted(directory.rglob('*')) if path.is_file())
    paths=list(dict.fromkeys(paths));hashes={str(path):sha(path) for path in paths}
    for path,digest in parent['input_sha256'].items():assert hashes[path]==digest
    for name,digest in parent['output_fit_sha256'].items():assert hashes[str(args.fit_dir/name)]==digest
    for directory,manifest in reference_manifests:
        for path,digest in manifest['input_sha256'].items():assert hashes[path]==digest
        for entry in manifest['files']:assert hashes[str(directory/entry['file'])]==entry['sha256']
        for name,digest in manifest['output_csv_sha256'].items():assert hashes[str(directory/name)]==digest
    flags=read_flags(training);selected=[f'{"_".join(pair)}_fold0_local_only_fit.npz' for pair in PAIRS]
    for name in selected:
        f=load_fit(args.fit_dir/name,parent['output_fit_sha256'][name])
        validate_source_mapping(f,name,flags)
        for graph in range(2):reconstruct(f,graph)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):raise ValueError('Output directory must be empty')
    args.output_dir.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    jobs=[(i,args.fit_dir,args.output_dir,parent['output_fit_sha256'][name],flags) for i,name in enumerate(selected)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(process,jobs))
    else:results=[process(job) for job in jobs]
    for suffix,key in (('area_incremental_response','area'),('unit_incremental_response','units'),('area_psth','psth'),('prefix_checks','prefix'),('source_area_checks','source_checks'),('input_integrals','integrals')):
        write(args.output_dir/f'{suffix}.csv',[row for result in results for row in result[key]])
    for path,digest in hashes.items():assert sha(path)==digest,path
    files=[entry for result in results for entry in result['files']];assert len(files)==48
    manifest=dict(script_sha256=sha(__file__),input_sha256=hashes,files=files,output_csv_sha256={path.name:sha(path) for path in args.output_dir.glob('*.csv')},
        trials=TRIALS,graphs_per_pair=2,fold=0,elapsed_s=time.monotonic()-started,
        scope='48 actual vector-input regional LIF simulations. No fitting or additional source selection; each area uses its own TRAIN-selected source arrival/tau/current. All240 five-source pulse reference realizations are immutable exact-replay checks, not composed output. No observed biological paired-pulse validation.',
        source_comparison='Each region actual full burn-in events/pre-reset/physical traces/external states/finals exactly match its selected full-N same-graph/seed source pulse file; full RNG dimensions and draw order remain unchanged. No cross-area active weights; this contract does not generalize to coupled networks.',
        response='Each unit count window uses its own regional input arrival. First effect=first-only−blank in own100ms window; second increment=paired−first-only in own second100ms window. Ratioofareameans definedonlypositivefirst; signed and undefined rows kept. r/q/h/w carry throughOFF/gap; nochargecompensation.',
        clock='One common unshifted known command schedule; each region shifted by its own input arrival. Canonical integer half-open ON/OFF envelope asserted for each area; declared/engine pulses and step bounds saved. No spike retiming.',
        rows=dict(simulations=48,area_responses=sum(len(result['area']) for result in results),source_area_checks=sum(len(result['source_checks']) for result in results),prefix_checks=sum(len(result['prefix']) for result in results)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status='complete',simulations=48,elapsed_s=manifest['elapsed_s'])),flush=True)


if __name__=='__main__':main()
