"""Frozen raw-event OUTER timing evaluation; no network run or model selection.

Exact four-tau population distances/counts/nonempty-normalized shape use the
immutable timing helper. Supplementary joint2area RBF U-statistic uses tau5 and
bandwidth²=median of ALL distinct same-condition REAL TRAIN repeat jointd².
The bandwidth is frozen by pair/fold before any outer archive is read, never
chosen from outer data. It can detect joint-distribution differences including
dependencies, but mean/count changes also affect it and cannot identify a route.

The raw U estimates stay signed. Population interpretations assume independent
repeats sharing the appropriate condition-wise feature expectation (for example,
exchangeable repeats); export-group drift limits them to descriptive model
checks. No pvalues, significance thresholds or biological-identification claim.
RBF MMD primary reference:Grettonetal2012,JMLR13:723–773
https://jmlr.csail.mit.edu/papers/v13/gretton12a.html
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations,product
import csv,json,time
from pathlib import Path

import numpy as np

import mechanistic_crossarea_experiment as experiment
import mechanistic_crossarea_timing as timing
from mechanistic_lif_fit import sha,write
lif=experiment.lif
OUT=lif.ROOT/'results/mechanistic_crossarea_timing'
TAU_RBF_S=.005


def joint_distance_matrix(cells):
    n=len(cells);norm=np.array([np.mean([timing.measure_inner(cell[a],cell[a],[TAU_RBF_S])[0] for a in (0,1)]) for cell in cells])
    matrix=np.zeros((n,n))
    for i in range(n):
        for j in range(i):
            cross=np.mean([timing.measure_inner(cells[i][a],cells[j][a],[TAU_RBF_S])[0] for a in (0,1)])
            value=float(norm[i]+norm[j]-2*cross)
            if value < -1e-9:raise FloatingPointError('Negative joint squared Hilbert distance')
            matrix[i,j]=matrix[j,i]=max(value,0.)
    return matrix


def prepare_joint_rbf(real_train):
    """Use ONLY TRAIN6groups; all96×15distinct repeat pairs, no subsampling."""
    cells,meta=timing.collapse_cells(real_train['measures'],real_train['condition'],real_train['group'],real_train['weights'])
    values=[]
    for cond in sorted({row['condition'] for row in meta}):
        select=[i for i,row in enumerate(meta) if row['condition']==cond]
        if len(select)<2:raise ValueError('Two TRAINrepeat cells required for bandwidth')
        d=joint_distance_matrix([cells[i] for i in select]);values.extend(d[np.triu_indices(len(select),1)])
    if not values:raise ValueError('No TRAIN repeat pairs')
    median=float(np.median(values))
    return dict(tau_s=TAU_RBF_S,bandwidth_squared=median,bandwidth_defined=bool(median>0),training_repeat_pairs=len(values),
        training_conditions=len(set(row['condition'] for row in meta)),rule='median_ALLdistinctwithincondition_REALTRAIN_jointd2; kernel=exp(-jointd2/(2*median)); noOUTERtuning')


def joint_rbf_rows(real_test,sim_measures,sim_conditions,sim_groups,sim_weights,bandwidth):
    real,rm=timing.collapse_cells(real_test['measures'],real_test['condition'],real_test['group'],real_test['weights'])
    sim,sm=timing.collapse_cells(sim_measures,sim_conditions,sim_groups,sim_weights)
    conditions={row['condition'] for row in rm}
    if conditions!={row['condition'] for row in sm} or conditions!=set(range(96)):raise ValueError('All96condition strata required')
    rows=[]
    for cond in sorted(conditions):
        ri=[i for i,row in enumerate(rm) if row['condition']==cond];si=[i for i,row in enumerate(sm) if row['condition']==cond];nr=len(ri);ns=len(si)
        if nr<2 or ns<2:raise ValueError('Distinct heldout repeats required')
        if bandwidth['bandwidth_defined']:
            cells=[real[i] for i in ri]+[sim[i] for i in si];dist=joint_distance_matrix(cells)
            kernel=np.exp(-dist/(2.*bandwidth['bandwidth_squared']))
            rr=float(np.mean([kernel[i,j] for i,j in combinations(range(nr),2)]))
            ss=float(np.mean([kernel[i,j] for i,j in combinations(range(nr,nr+ns),2)]))
            rs=float(np.mean([kernel[i,j] for i,j in product(range(nr),range(nr,nr+ns))]))
            value=rr+ss-2*rs
        else:rr=ss=rs=value=None
        rows.append(dict(condition=int(cond),tau_s=TAU_RBF_S,real_repeat_cells=nr,sim_repeat_cells=ns,
            real_real_rbf=rr,sim_sim_rbf=ss,real_sim_rbf=rs,joint_rbf_u=value,**{k:v for k,v in bandwidth.items() if k!='tau_s'}))
    return rows


def read_metadata(path,digest):
    assert sha(path)==digest
    fields=('pair','fold','area','readout_indices','parameters_json','archive_paths','archive_sha256','candidate_names','candidate_families',
        'candidate_strength_ns','family_winner_indices','family_no_eligible_candidate','selected_candidate_index','no_eligible_candidate',
        'candidate_eligible','candidate_rate_closure_pass','candidate_fano_valid','candidate_fano_guard_pass',
        'sim_conditions','sim_groups','sim_weights','train_rows','test_rows','mat_sources_json','parent_regional_fit_sha256')
    with np.load(path,allow_pickle=False) as z:return {key:z[key].copy() for key in fields}


def write_rows(stream,writer,rows):
    if not rows:return writer
    if writer is None:writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
    writer.writerows(rows);return writer


def process(job):
    pair_index,fold,fit_dir,out,digest=job;names=experiment.fit.coarse.PAIRS[pair_index];tag='_'.join(names);filename=f'{tag}_fold{fold}_fit.npz'
    f=read_metadata(fit_dir/filename,digest);pair=f['pair'].item();assert int(f['fold'])==fold
    raw=timing.real_population_events(names)
    assert raw['sources']==json.loads(f['mat_sources_json'].item())
    test=np.isin(raw['group'],experiment.fit.coarse.FOLDS[fold]);train=~test
    np.testing.assert_array_equal(raw['source_rows'][test],f['test_rows']);np.testing.assert_array_equal(raw['source_rows'][train],f['train_rows'])
    training=timing.subset_recordings(raw,train);actual=timing.subset_recordings(raw,test)
    # Freeze the bandwidth BEFORE opening any outer candidate event archive.
    bandwidth=prepare_joint_rbf(training)
    assert bandwidth['training_conditions']==96 and bandwidth['training_repeat_pairs']==1440
    summary=[];rbf_summary=[];files=[]
    condition_path=out/f'{tag}_fold{fold}_condition_timing.csv';rbf_path=out/f'{tag}_fold{fold}_condition_joint_rbf.csv'
    p=lif.Parameters(**json.loads(f['parameters_json'].item()));started=time.monotonic()
    with condition_path.open('w',newline='') as stream,rbf_path.open('w',newline='') as rbf_stream:
        writer=rbf_writer=None
        for index,(name,archive_path,digest) in enumerate(zip(f['candidate_names'],f['archive_paths'],f['archive_sha256'])):
            archive_path=Path(str(archive_path));assert sha(archive_path)==str(digest)
            with np.load(archive_path,allow_pickle=False) as archive:
                for graph in range(2):
                    prefix=f'outer_graph{graph}_';steps=archive[prefix+'spike_step'];trial=archive[prefix+'spike_trial'];unit=archive[prefix+'spike_unit']
                    netprefix=prefix+'network_';network_area=archive[netprefix+'area'];readout=archive[netprefix+'readout_indices']
                    np.testing.assert_array_equal(network_area[readout],f['area']);np.testing.assert_array_equal(readout,f['readout_indices'])
                    measures=timing.population_measures_from_events(p.start_s+steps*p.dt_s,trial,unit,192,network_area,readout,
                        expected_observed_counts=tuple(int(sum(f['area']==a)) for a in (0,1)))
                    report=timing.evaluate_condition_matched(actual['measures'],measures,actual['condition'],actual['group'],f['sim_conditions'],f['sim_groups'],actual['weights'],f['sim_weights'],required_conditions=np.arange(96))
                    context=dict(pair=pair,fold=fold,candidate_index=index,candidate=str(name),family=str(f['candidate_families'][index]),strength_ns=float(f['candidate_strength_ns'][index]),graph_index=graph,
                        candidate_eligible=bool(f['candidate_eligible'][index]),rate_closure_pass=bool(f['candidate_rate_closure_pass'][index]),fano_valid=bool(f['candidate_fano_valid'][index]),fano_guard_pass=bool(f['candidate_fano_guard_pass'][index]),guard_context='new_matched_local_reference')
                    writer=write_rows(stream,writer,[dict(context,**row) for row in report['condition_rows']])
                    summary.extend(dict(context,model=str(name),**row) for row in report['summary_rows'])
                    rbf=joint_rbf_rows(actual,measures,f['sim_conditions'],f['sim_groups'],f['sim_weights'],bandwidth)
                    rbf_writer=write_rows(rbf_stream,rbf_writer,[dict(context,**row) for row in rbf])
                    rbf_summary.append(dict(context,model=str(name),conditions=len(rbf),**bandwidth,
                        joint_rbf_u=float(np.mean([row['joint_rbf_u'] for row in rbf])) if bandwidth['bandwidth_defined'] else None))
        # The historical reference is its ACTUAL full raw regional output, not
        # the5ms cache and not a newly simulated or retuned reference. It is
        # scored with the identical real fold and TRAIN-only RBF bandwidth.
        historical_path=experiment.regional.OUT/f'{tag}_fold{fold}_local_only_fit.npz'
        assert sha(historical_path)==f['parent_regional_fit_sha256'].item()
        with np.load(historical_path,allow_pickle=False) as historical:
            np.testing.assert_array_equal(historical['area'],f['area'])
            for key in ('sim_conditions','sim_groups','sim_weights','test_rows'):
                np.testing.assert_array_equal(historical[key],f[key])
            assert json.loads(historical['parameters_json'].item())==json.loads(f['parameters_json'].item())
            for graph in range(2):
                prefix=f'regional_outer_graph{graph}_';steps=historical[prefix+'spike_step']
                times=p.start_s+steps*p.dt_s
                np.testing.assert_array_equal(times,historical[prefix+'spike_time_s'])
                measures=timing.population_measures_from_events(times,historical[prefix+'spike_trial'],historical[prefix+'spike_unit'],192,
                    historical['area'],historical['readout_indices'],expected_observed_counts=raw['observed_counts'])
                report=timing.evaluate_condition_matched(actual['measures'],measures,actual['condition'],actual['group'],f['sim_conditions'],f['sim_groups'],actual['weights'],f['sim_weights'],required_conditions=np.arange(96))
                context=dict(pair=pair,fold=fold,candidate_index=-1,candidate='historical_regional',family='historical_regional',strength_ns=0.,graph_index=graph,
                    candidate_eligible=not bool(historical['no_eligible_candidate']),rate_closure_pass=None,fano_valid=None,fano_guard_pass=None,
                    guard_context='historical_regional_area_source_guards')
                writer=write_rows(stream,writer,[dict(context,**row) for row in report['condition_rows']])
                summary.extend(dict(context,model='historical_regional',**row) for row in report['summary_rows'])
                rbf=joint_rbf_rows(actual,measures,f['sim_conditions'],f['sim_groups'],f['sim_weights'],bandwidth)
                rbf_writer=write_rows(rbf_stream,rbf_writer,[dict(context,**row) for row in rbf])
                rbf_summary.append(dict(context,model='historical_regional',conditions=len(rbf),**bandwidth,
                    joint_rbf_u=float(np.mean([row['joint_rbf_u'] for row in rbf])) if bandwidth['bandwidth_defined'] else None))
    # Selection aliases reference the same fixed archive; no extra simulations
    # or outer-selected winner are introduced by the report.
    for source,target,failed in [*[(int(index),'family_'+family,bool(failed)) for family,index,failed in zip(experiment.engine.FAMILIES,f['family_winner_indices'],f['family_no_eligible_candidate'])],
                                  (int(f['selected_candidate_index']),'selected',bool(f['no_eligible_candidate']))]:
        summary.extend(dict(row,model=target,no_eligible_candidate=failed) for row in list(summary) if row['model']==str(f['candidate_names'][source]))
        rbf_summary.extend(dict(row,model=target,no_eligible_candidate=failed) for row in list(rbf_summary) if row['model']==str(f['candidate_names'][source]))
    for path in (condition_path,rbf_path):files.append(dict(file=path.name,sha256=sha(path)))
    print(json.dumps(dict(pair=pair,fold=fold,status='exact_timing_complete',elapsed_s=round(time.monotonic()-started,2))),flush=True)
    return dict(summary=summary,rbf_summary=rbf_summary,bandwidth=dict(pair=pair,fold=fold,**bandwidth),files=files)


def checks():
    make=lambda c,v:(timing.SpikeMeasure(np.asarray(c),np.ones(len(c))),timing.SpikeMeasure(np.asarray(v),np.ones(len(v))))
    # Same marginal mean timing but different two-area association.
    r=[make([.1],[.1]),make([.2],[.2])];s=[make([.1],[.2]),make([.2],[.1])]
    d=joint_distance_matrix(r+s);assert np.allclose(d,d.T) and np.all(np.diag(d)==0)
    kernel=np.exp(-d/(2*.5))
    # Exact two-point population embeddings: identical marginal means give
    # zero direct-sum LINEAR discrepancy, whereas the joint RBF distinguishes
    # coupled early/early+late/late from opposite early/late+late/early trials.
    linear=d[:2,2:].mean()-.5*(d[:2,:2].mean()+d[2:,2:].mean())
    gaussian=kernel[:2,:2].mean()+kernel[2:,2:].mean()-2*kernel[:2,2:].mean()
    assert abs(linear)<1e-12 and gaussian>0.
    # Bandwidth preparation has no simulator or heldout argument; all repeat
    # pair counts are deterministic and never sampled/nearest-neighbor chosen.
    train=dict(measures=r+r,condition=np.array([0,0,1,1]),group=np.array([0,1,0,1]),weights=np.ones(4))
    band=prepare_joint_rbf(train);assert band['training_repeat_pairs']==2 and band['training_conditions']==2
    assert band['bandwidth_squared']>0 and band['bandwidth_defined']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--fit-dir',type=Path,default=experiment.OUT);parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,choices=(1,2),default=2);parser.add_argument('--check-only',action='store_true');args=parser.parse_args();checks()
    if args.check_only:print('Exact jointkernel/TRAIN-only bandwidth checksPASS; no actual main outputs read.');return
    mp=args.fit_dir/'manifest.json'
    if not mp.is_file():raise RuntimeError('Completed16 mainfits required before outertiming')
    m=json.loads(mp.read_text());assert m['script_sha256']==sha(experiment.__file__) and m['rows']['fits']==16
    expected={f'{"_".join(names)}_fold{fold}_fit.npz' for names in experiment.fit.coarse.PAIRS for fold in range(4)};assert set(m['output_fit_sha256'])==expected
    paths=[Path(__file__),Path(timing.__file__),Path(experiment.__file__),mp];paths.extend(Path(path) for path in m['input_sha256']);paths.extend(args.fit_dir/name for name in expected)
    archives={};historical_paths={}
    for name in expected:
        f=read_metadata(args.fit_dir/name,m['output_fit_sha256'][name]);archives.update({str(path):str(digest) for path,digest in zip(f['archive_paths'],f['archive_sha256'])})
        historical_paths[str(experiment.regional.OUT/name.replace('_fit.npz','_local_only_fit.npz'))]=f['parent_regional_fit_sha256'].item()
    assert len(archives)==240 and len(historical_paths)==16
    expected_archives={str((args.fit_dir/path).resolve()):digest for path,digest in m['raw_output_sha256'].items()}
    assert {str(Path(path).resolve()):digest for path,digest in archives.items()}==expected_archives
    paths.extend(Path(path) for path in (*archives,*historical_paths));paths=list(dict.fromkeys(paths));hashes={str(path):sha(path) for path in paths}
    for path,digest in m['input_sha256'].items():assert hashes[path]==digest
    for name,digest in m['output_fit_sha256'].items():assert hashes[str(args.fit_dir/name)]==digest
    for path,digest in archives.items():assert hashes[path]==digest
    for path,digest in historical_paths.items():assert hashes[path]==digest
    if args.output_dir.exists() and any(args.output_dir.iterdir()):raise ValueError('Newempty outputdirectory required')
    args.output_dir.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    jobs=[(pair,fold,args.fit_dir,args.output_dir,m['output_fit_sha256'][f'{"_".join(names)}_fold{fold}_fit.npz']) for pair,names in enumerate(experiment.fit.coarse.PAIRS) for fold in range(4)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(process,jobs))
    else:results=[process(job) for job in jobs]
    write(args.output_dir/'summary.csv',[row for result in results for row in result['summary']]);write(args.output_dir/'joint_rbf_summary.csv',[row for result in results for row in result['rbf_summary']]);write(args.output_dir/'joint_rbf_bandwidth.csv',[result['bandwidth'] for result in results])
    for path,digest in hashes.items():assert sha(path)==digest,path
    files=[entry for result in results for entry in result['files']]
    manifest=dict(script_sha256=sha(__file__),input_sha256=hashes,files=files,output_csv_sha256={path.name:sha(path) for path in args.output_dir.glob('*.csv')},elapsed_s=time.monotonic()-started,
        taus_s=timing.TAUS_S.tolist(),exact='Raw30kHzEID118 times and actualsimENDsteps; retain[0,.5) and completecausalexponentialtails; Kexp(-absdt/tau),mass1/Nobserved,2xoriginalvanRossumsquared. Hiddenexcluded,fixedreadoutcounts,noarbitraryunit/trialmatching.',
        repeats='Everycondition/allrepeatcells; inverseexportmultiplicitycollapseinHilbertspace; equal96conditionandequalareameans. D_RS,D_RR,D_SS,signedU,countandconditionalnonemptyshapewithcoverage. Shape/countarenotadditivedecomposition. Negativesignedscoresretained.',
        joint_rbf='SUPPLEMENTARYtau5RBFonjoint2areaexactHilbertd2; bandwidthsquared=medianALLdistinctsameconditionREALTRAINrepeatjointd2 BEFOREouterarchivesread, expected1440pairs. Kernel exp(-d2/(2median));zeromedianflagundefined. Noouterbandwidth/modelchoice. Jointdistributiondifferencescanreflectmean/count/dependencychanges,notuniqueconnectivity.',
        scope='Postprocessingonly,all15fixedcandidatearchives/twooutergraphs/fourpairs/fourfolds PLUS32cachedrawhistoricalregionaloutergraphs,not5mscounts. Historicalownarea-sourceeligibilityisnotthenewmatchedlocalguard; unavailablematchedguardfieldsblank. Family/selectedaliasesnotnewdraws. Noadditionalnetworkrun/refit/selection/pvalue. Exportgroupdriftandexploredfoldspreventindependentconfirmatoryinterpretation.',
        rows=dict(cases=16,fixed_candidate_graphs=480,cached_historical_graphs=32,summary=sum(len(result['summary']) for result in results),joint_rbf_summary=sum(len(result['rbf_summary']) for result in results)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status='complete',elapsed_s=manifest['elapsed_s'])),flush=True)


if __name__=='__main__':main()
