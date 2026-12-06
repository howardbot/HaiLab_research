"""Fixed two-arm noise pulse extension; reference frozen four-arm controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
import csv,json,time
from pathlib import Path

import numpy as np

import mechanistic_lif_noise as noise
import mechanistic_combined_pulses as controls

lif=noise.lif
OUT=lif.ROOT/'results/mechanistic_noise_pulses'
CONTROL_OUT=controls.OUT
INDICES=(4,5)
sha=controls.sha
write=controls.write


def flags(path):
    rows=list(csv.DictReader(Path(path).open()))
    answer={}
    names=('rate_closure_pass','fano_valid','fano_guard_pass','eligible','selected','no_eligible_candidate',
           'frozen_noise','mean_relative_rate_error','training_fano_distance','training_window_rmse','noise_gain','noise_sd_pa')
    for row in rows:
        if int(row['fold'])!=0 or row['family']!='local_only':continue
        fields=list(dict.fromkeys((*names,*(k for k,v in row.items() if v in ('True','False')))))
        answer[row['pair'],row['mechanism']]={f'fit_{k}':row[k] for k in fields}
    assert len(answer)==24
    return answer


def load(path):
    with np.load(path,allow_pickle=False) as z:
        keys=('pair','fold','family','parameters_json','model_parameters_json','model_noise_gain','model_noise_sd_pa',
              'area','mechanism_names','mechanism_json','all_mechanism_parameters','selected_mechanism',
              'selected_mechanism_index','no_eligible_candidate','frozen_noise','train_graph_seeds','test_graph_seeds',
              'test_seeds','test_inhibitory','test_weights_exc_ns','test_weights_inh_ns','readout_indices',
              'new_baseline_points','new_baseline_bracketed','new_baseline_closest_indices','new_baseline_selected_rates',
              'new_baseline_nonmonotonic','new_baseline_monotonic_violation_hz','new_baseline_rate_closure_pass','new_model_indices')
        return {k:z[k].copy() for k in keys}


def reconstruct(f,index,graph):
    p=lif.Parameters(**json.loads(f['model_parameters_json'][index].item()))
    base=lif.Parameters(**json.loads(f['parameters_json'].item()))
    assert p.dt_s==.0002 and p.start_s==-1.25 and p.end_s==.5
    np.testing.assert_array_equal(f['new_model_indices'],INDICES)
    assert p.noise_sd_pa==base.noise_sd_pa*noise.NOISE_GAINS[index]==float(f['model_noise_sd_pa'][index])
    assert float(f['model_noise_gain'][index])==noise.NOISE_GAINS[index]
    expected=replace(base,noise_sd_pa=p.noise_sd_pa)
    assert asdict(p)==asdict(expected)
    p=replace(p,end_s=.9)
    network=lif.build_network(*(int(sum(f['area']==a)) for a in (0,1)),p,seed=int(f['test_graph_seeds'][graph]))
    assert int(f['test_graph_seeds'][graph]) not in f['train_graph_seeds']
    for key in ('area','readout_indices'):np.testing.assert_array_equal(network[key],f[key])
    np.testing.assert_array_equal(network['inhibitory'],f['test_inhibitory'][graph])
    for key in ('weights_exc_ns','weights_inh_ns'):np.testing.assert_array_equal(network[key],f['test_'+key][graph])
    exc,inh=lif.active_weights(network,'local_only')
    for active,key in ((exc,'weights_exc_ns'),(inh,'weights_inh_ns')):
        np.testing.assert_array_equal(active[0],network[key][0]);assert not np.any(active[1:])
    params=f['all_mechanism_parameters'][index]
    bindex=index-4
    chosen=f['new_baseline_points'][bindex,f['new_baseline_closest_indices'][bindex],np.arange(2)]
    np.testing.assert_array_equal(params[:2],chosen)
    return p,noise.recruitment.current_network(network,params)


def checks():
    controls.checks()
    base=replace(lif.Parameters(),dt_s=.0002,start_s=-1.25,end_s=.5,noise_sd_pa=20.)
    graph=lif.build_network(2,2,base,seed=773)
    points=np.arange(44,dtype=float).reshape(2,11,2)
    closest=np.array([[3,7],[5,2]])
    parameters=np.zeros((6,6))
    for k,index in enumerate(INDICES):parameters[index,:2]=points[k,closest[k],np.arange(2)]
    f=dict(parameters_json=np.asarray(json.dumps(asdict(base))),
           model_parameters_json=np.array([json.dumps(asdict(noise.arm_parameters(base,i))) for i in range(6)]),
           model_noise_gain=noise.NOISE_GAINS,model_noise_sd_pa=np.array([noise.arm_parameters(base,i).noise_sd_pa for i in range(6)]),
           new_model_indices=np.array(INDICES),area=graph['area'],readout_indices=graph['readout_indices'],
           train_graph_seeds=np.array([770,771]),test_graph_seeds=np.array([773,773]),
           test_inhibitory=np.array([graph['inhibitory']]*2),test_weights_exc_ns=np.array([graph['weights_exc_ns']]*2),
           test_weights_inh_ns=np.array([graph['weights_inh_ns']]*2),all_mechanism_parameters=parameters,
           new_baseline_points=points,new_baseline_closest_indices=closest)
    for index in INDICES:
        p,model=reconstruct(f,index,0)
        assert p.noise_sd_pa==(40. if index==4 else 80.)
        np.testing.assert_array_equal(model['baseline_current_pa'],parameters[index,:2][graph['area']])


def process(job):
    pair_index,fit_dir,out,fit_sha,table=job
    names=controls.PAIRS[pair_index];pair='/'.join(names);tag='_'.join(names)
    filename=f'{tag}_fold0_local_only_fit.npz';path=fit_dir/filename
    assert sha(path)==fit_sha
    f=load(path)
    assert (f['pair'].item(),int(f['fold']),f['family'].item())==(pair,0,'local_only')
    assert json.loads(f['mechanism_json'].item())==[asdict(m) for m in noise.MECHANISMS]
    np.testing.assert_array_equal(f['mechanism_names'],[m.name for m in noise.MECHANISMS])
    assert f['all_mechanism_parameters'].shape==(6,6)
    rows=[];units=[];psths=[];files=[];prefix=[]
    for index in INDICES:
        mechanism=noise.MECHANISMS[index];bindex=index-4
        for graph in range(2):
            p,network=reconstruct(f,index,graph);n=len(f['area']);area=f['area']
            assert tuple(int(sum(area==a)) for a in (0,1))==controls.OBSERVED_COUNTS[pair_index]
            seed=int(p.seed)+17000000+100*pair_index+graph
            assert seed not in f['test_seeds']
            context=dict(pair=pair,family='local_only',fold=0,mechanism=mechanism.name,mechanism_index=index,
                         graph_index=graph,graph_seed=int(f['test_graph_seeds'][graph]),simulation_seed=seed,n_trials=24,
                         noise_gain=float(f['model_noise_gain'][index]),noise_sd_pa=p.noise_sd_pa,
                         fit_baseline_stage_pass=bool(f['new_baseline_rate_closure_pass'][bindex]),
                         fit_baseline_all_bracketed=bool(np.all(f['new_baseline_bracketed'][bindex])),
                         fit_baseline_any_nonmonotonic=bool(np.any(f['new_baseline_nonmonotonic'][bindex])),
                         **table[pair,mechanism.name])
            draws={}
            for case in controls.pulse_cases():
                d=noise.combined.simulate(network,p,case['input_pulses'],24,seed,mechanism)
                controls.check_adaptation_from_spikes(d,p,mechanism);draws[case['case']]=d
            first=draws['first_only_100ms'];blank=draws['blank']
            fc=controls.window_counts(first,p,n,.05,.15);bc=controls.window_counts(blank,p,n,.05,.15);ev=fc.astype(float)-bc
            for case in controls.pulse_cases():
                d=draws[case['case']]
                np.testing.assert_array_equal(controls.prefix_events(d,p,.05),controls.prefix_events(blank,p,.05))
                controls.check_state_prefix(d,blank,.05)
                if case['second_arrival_s'] is not None:
                    left=case['second_arrival_s']
                    np.testing.assert_array_equal(controls.prefix_events(d,p,left),controls.prefix_events(first,p,left))
                    controls.check_state_prefix(d,first,left)
                    second=controls.window_counts(d,p,n,left,left+.1);late=controls.window_counts(first,p,n,left,left+.1);increment=second.astype(float)-late
                    identity=dict(context,case=case['case'],gap_s=case['gap_s'],first_window_start_s=.05,first_window_end_s=.15,
                                  second_window_start_s=left,second_window_end_s=left+.1)
                    ar,ur=controls.response_rows(ev,increment,area,network['labels'],identity);rows.extend(ar);units.extend(ur)
                    prefix.append(dict(pair=pair,mechanism=mechanism.name,graph_index=graph,case=case['case'],pre_second_spikes_exact=True,
                                       pre_second_qe_qi_h_physical_states_exact=True,pre_second_adaptation_exact=True))
                else:second=np.empty((0,n),int);late=np.empty_like(second);increment=np.empty_like(second,dtype=float)
                counts=controls.binned_counts(d,p,n);curve=counts.mean(0)/.01
                centers=-.25+(np.arange(counts.shape[1])+.5)*.01
                acurve=np.column_stack([curve[:,area==a].mean(1) for a in (0,1)])
                for a,name in enumerate(('CIP','V3A')):
                    psths.extend(dict(context,case=case['case'],area=name,time_s=float(t),rate_hz=float(r)) for t,r in zip(centers,acurve[:,a]))
                name=f'{tag}_fold0_{mechanism.name}_graph{graph}_{case["case"]}.npz'
                meta=dict(pair=pair,family='local_only',fold=0,mechanism=mechanism.name,mechanism_index=index,
                    mechanism_json=json.dumps(asdict(mechanism),sort_keys=True),selected_fit_mechanism=f['selected_mechanism'],
                    selected_fit_mechanism_index=f['selected_mechanism_index'],graph_index=graph,graph_seed=int(f['test_graph_seeds'][graph]),
                    case=case['case'],gap_s=np.nan if case['gap_s'] is None else case['gap_s'],
                    stimulus_pulses=np.asarray(case['stimulus_pulses']).reshape(-1,2),input_pulses=np.asarray(case['input_pulses']).reshape(-1,2),
                    total_on_s=case['total_on_s'],common_arrival_s=.05,parameters_json=json.dumps(asdict(p),sort_keys=True),
                    parent_parameters_json=f['model_parameters_json'][index],parent_fit_file=filename,parent_fit_sha256=fit_sha,
                    fitted_current_parameters=f['all_mechanism_parameters'][index],parameter_names=np.asarray(noise.recruitment.PARAMETER_NAMES),
                    noise_gain=float(f['model_noise_gain'][index]),noise_sd_pa=p.noise_sd_pa,frozen_noise=f['frozen_noise'],
                    parent_baseline_parameters=f['all_mechanism_parameters'][index,:2],
                    parent_baseline_bracketed=f['new_baseline_bracketed'][bindex],parent_baseline_selected_rates=f['new_baseline_selected_rates'][bindex],
                    parent_baseline_closest_indices=f['new_baseline_closest_indices'][bindex],parent_baseline_nonmonotonic=f['new_baseline_nonmonotonic'][bindex],
                    parent_baseline_monotonic_violation_hz=f['new_baseline_monotonic_violation_hz'][bindex],
                    parent_baseline_rate_closure_pass=f['new_baseline_rate_closure_pass'][bindex],fitting_flags_json=json.dumps(table[pair,mechanism.name],sort_keys=True),
                    area=area,labels=network['labels'],inhibitory=network['inhibitory'],readout_indices=network['readout_indices'],
                    weights_exc_ns=network['weights_exc_ns'],weights_inh_ns=network['weights_inh_ns'],baseline_current_pa=network['baseline_current_pa'],
                    visual_current_pa=network['visual_current_pa'],visual_current_exc_pa=network['visual_current_exc_pa'],visual_current_inh_pa=network['visual_current_inh_pa'],
                    first_only_window_counts=fc,blank_first_window_counts=bc,first_evoked_counts=ev,second_window_counts=second,
                    first_only_second_window_counts=late,second_increment_counts=increment,counts10ms=counts,psth_centers_s=centers,
                    unit_psth_hz=curve,area_psth_hz=acurve)
                np.savez_compressed(out/name,**d,**meta);files.append(dict(file=name,sha256=sha(out/name)))
        print(json.dumps(dict(pair=pair,mechanism=mechanism.name)),flush=True)
    return dict(area=rows,units=units,psth=psths,files=files,prefix=prefix)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-dir',type=Path,default=noise.OUT);parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,choices=(1,2),default=2);parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();checks()
    if args.check_only:
        print('Frozen protocol checks pass; no actual main inputs or pulse outcomes read.');return
    mp=args.fit_dir/'manifest.json'
    if not mp.is_file():raise RuntimeError('Completed16-fit noise main manifest required')
    parent=json.loads(mp.read_text())
    assert parent['script_sha256']==sha(noise.__file__)
    assert parent['rows']['fits']==16 and len(parent['output_fit_sha256'])==16
    expected={f'{"_".join(pair)}_fold{fold}_local_only_fit.npz' for pair in controls.PAIRS for fold in range(4)}
    assert set(parent['output_fit_sha256'])==expected
    assert parent['mechanisms']==[asdict(m) for m in noise.MECHANISMS]
    cp=CONTROL_OUT/'manifest.json';cm=json.loads(cp.read_text())
    assert cm['rows']['simulations']==192 and cm['script_sha256']==sha(controls.__file__)
    paths=[Path(__file__),Path(noise.__file__),Path(controls.__file__),mp,cp,args.fit_dir/'training_candidates.csv']
    paths.extend(Path(p) for p in parent['input_sha256']);paths.extend(Path(p) for p in cm['input_sha256'])
    paths.extend(args.fit_dir/n for n in parent['output_fit_sha256']);paths.extend(CONTROL_OUT/r['file'] for r in cm['files'])
    paths.extend(CONTROL_OUT/n for n in cm['output_csv_sha256']);paths=list(dict.fromkeys(paths))
    hashes={str(p):sha(p) for p in paths}
    for path,h in parent['input_sha256'].items():assert hashes[path]==h
    for name,h in parent['output_fit_sha256'].items():assert hashes[str(args.fit_dir/name)]==h
    for path,h in cm['input_sha256'].items():assert hashes[path]==h
    for row in cm['files']:assert hashes[str(CONTROL_OUT/row['file'])]==row['sha256']
    for name,h in cm['output_csv_sha256'].items():assert hashes[str(CONTROL_OUT/name)]==h
    table=flags(args.fit_dir/'training_candidates.csv')
    names=[f'{"_".join(pair)}_fold0_local_only_fit.npz' for pair in controls.PAIRS]
    for filename in names:
        f=load(args.fit_dir/filename)
        for index in INDICES:
            for graph in range(2):reconstruct(f,index,graph)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):raise ValueError('Output directory must be empty')
    args.output_dir.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    jobs=[(i,args.fit_dir,args.output_dir,parent['output_fit_sha256'][name],table) for i,name in enumerate(names)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:result=list(pool.map(process,jobs))
    else:result=[process(job) for job in jobs]
    for suffix,key in (('area_incremental_response','area'),('unit_incremental_response','units'),('area_psth','psth'),('prefix_checks','prefix')):
        write(args.output_dir/f'{suffix}.csv',[r for x in result for r in x[key]])
    for suffix in ('area_incremental_response','unit_incremental_response','area_psth'):
        old=list(csv.DictReader((CONTROL_OUT/f'{suffix}.csv').open()))
        new=list(csv.DictReader((args.output_dir/f'{suffix}.csv').open()))
        write(args.output_dir/f'six_model_{suffix}.csv',
              [dict(r,source_result='frozen_combined_pulses',source_selection_context='four_arm_combined',
                    current_six_pool_selected=table[r['pair'],r['mechanism']]['fit_selected'],
                    current_six_pool_eligible=table[r['pair'],r['mechanism']]['fit_eligible']) for r in old]+
              [dict(r,source_result='new_noise_pulses',source_selection_context='six_arm_noise',
                    current_six_pool_selected=table[r['pair'],r['mechanism']]['fit_selected'],
                    current_six_pool_eligible=table[r['pair'],r['mechanism']]['fit_eligible']) for r in new])
    for path,h in hashes.items():assert sha(path)==h,path
    files=[r for x in result for r in x['files']];assert len(files)==96
    manifest=dict(script_sha256=sha(__file__),input_sha256=hashes,files=files,
        output_csv_sha256={p.name:sha(p) for p in args.output_dir.glob('*.csv')},mechanisms=[asdict(m) for m in noise.NEW_MECHANISMS],
        all_six_mechanisms=[asdict(m) for m in noise.MECHANISMS],new_model_indices=INDICES,
        trials=24,graphs_per_pair=2,fold=0,cases=controls.pulse_cases(),elapsed_s=time.monotonic()-start,
        control_result_dir=str(CONTROL_OUT),control_npz_files=cm['files'],
        scope='Only96 new simulations of two fixed b25 noise arms. Existing192 four-arm controls are immutable and included in six-model CSVs exactly by value, without resimulation. No fitting, outcome selection or biological paired-pulse validation.',
        selection_context='Source fit_selected and selected_fit metadata retain their original four-arm pool for cached controls and six-arm pool for new noise arms. The joined CSVs label source_selection_context and separately attach current_six_pool_selected/current_six_pool_eligible from the completed noise TRAIN table. Original source flags are never overwritten.',
        physical='Use model_parameters_json for each arm directly: own sigma,ownfittedcurrents,exactsamegraph/noisestandardnormalseed/protocol. No second multiplication of sigma. Start−1.25,end.9,dt.2ms. All qE/qI/h/w carry between pulses. Full burn-in events and physical states saved.',
        response='Frozen first-only minusblank andpaired minusfirst-only half-open100mscounterfactual windows. Allsigned effects/undefinedratios/fittingfailures retained. Prefixspikes/physicalstatesincludingw andraw-eventwcheckedexactly.',
        rows=dict(simulations=96,area_responses=sum(len(x['area']) for x in result),prefix_checks=sum(len(x['prefix']) for x in result)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='complete',simulations=96,elapsed_s=manifest['elapsed_s'])),flush=True)


if __name__=='__main__':main()
