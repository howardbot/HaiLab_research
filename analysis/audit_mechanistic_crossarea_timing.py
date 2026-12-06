from pathlib import Path
from collections import defaultdict
from itertools import combinations
import csv,hashlib,json,sys
import numpy as np
sys.path.insert(0,str(Path.cwd()/'analysis'))
import mechanistic_crossarea_timing_report as report
import mechanistic_crossarea_timing as timing
root=report.OUT;sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda name:list(csv.DictReader((root/name).open()))
m=json.loads((root/'manifest.json').read_text());assert m['script_sha256']==sha(report.__file__)
for path,digest in m['input_sha256'].items():assert sha(path)==digest,path
for entry in m['files']:assert sha(root/entry['file'])==entry['sha256']
for name,digest in m['output_csv_sha256'].items():assert sha(root/name)==digest
assert m['rows']['fixed_candidate_graphs']==480 and m['rows']['cached_historical_graphs']==32
summary=read('summary.csv');rbf_summary=read('joint_rbf_summary.csv');bands=read('joint_rbf_bandwidth.csv')
assert len(summary)==9600 and len(rbf_summary)==800 and len(bands)==16
near=lambda a,b:np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10)
science=('real_sim_d2','real_repeat_d2','sim_repeat_d2','real_sim_count_d2','real_repeat_count_d2','sim_repeat_count_d2','signed_mean_discrepancy','signed_count_mean_discrepancy','predictive_excess_vs_real_repeat')
fixed={};fixed_rbf={}
for row in summary:
 if row['model']==row['candidate']:fixed[row['pair'],int(row['fold']),row['candidate'],int(row['graph_index']),row['area'],float(row['tau_s'])]=row
for row in rbf_summary:
 if row['model']==row['candidate']:fixed_rbf[row['pair'],int(row['fold']),row['candidate'],int(row['graph_index'])]=row
assert len(fixed)==6144 and len(fixed_rbf)==512
band_index={(row['pair'],int(row['fold'])):row for row in bands};assert len(band_index)==16
condition_count=0;rbf_count=0;shape_undefined_rows=0
for names in report.experiment.fit.coarse.PAIRS:
 tag='_'.join(names);pair='/'.join(names)
 for fold in range(4):
  accum={};accum_rbf={}
  with (root/f'{tag}_fold{fold}_condition_timing.csv').open(newline='') as stream:
   for row in csv.DictReader(stream):
    condition_count+=1;k=(row['candidate'],int(row['graph_index']),row['area'],float(row['tau_s']))
    value=accum.setdefault(k,dict(conditions=set(),totals=defaultdict(float),valid_shape=0,shape_sums=defaultdict(float),pair_counts=defaultdict(int)))
    cond=int(row['condition']);assert cond not in value['conditions'];value['conditions'].add(cond)
    nr=int(row['real_repeat_cells']);ns=int(row['sim_repeat_cells']);assert nr==ns==2
    for key in science:value['totals'][key]+=float(row[key])
    assert min(float(row[key]) for key in ('real_sim_d2','real_repeat_d2','sim_repeat_d2','real_sim_count_d2','real_repeat_count_d2','sim_repeat_count_d2'))>=-1e-10
    near(float(row['signed_mean_discrepancy']),float(row['real_sim_d2'])-.5*(float(row['real_repeat_d2'])+float(row['sim_repeat_d2'])))
    near(float(row['signed_count_mean_discrepancy']),float(row['real_sim_count_d2'])-.5*(float(row['real_repeat_count_d2'])+float(row['sim_repeat_count_d2'])))
    near(float(row['predictive_excess_vs_real_repeat']),float(row['real_sim_d2'])-float(row['real_repeat_d2']))
    for label,total in (('real_sim',4),('real_repeat',1),('sim_repeat',1)):
     assert int(row[label+'_pairs'])==total and 0<=int(row[label+'_shape_pairs'])<=total
     value['pair_counts'][label+'_pairs']+=total;value['pair_counts'][label+'_shape_pairs']+=int(row[label+'_shape_pairs'])
    valid=all(row[label+'_shape_d2']!='' for label in ('real_sim','real_repeat','sim_repeat'))
    if valid:
     value['valid_shape']+=1
     for label in ('real_sim','real_repeat','sim_repeat'):value['shape_sums'][label]+=float(row[label+'_shape_d2'])
    else:shape_undefined_rows+=1
  assert len(accum)==384
  for (candidate,graph,area,tau),value in accum.items():
   assert value['conditions']==set(range(96));row=fixed[pair,fold,candidate,graph,area,tau]
   for key in science:near(float(row[key]),value['totals'][key]/96)
   assert int(row['shape_complete_conditions'])==value['valid_shape']
   for label in ('real_sim','real_repeat','sim_repeat'):
    if value['valid_shape']:near(float(row[label+'_shape_d2']),value['shape_sums'][label]/value['valid_shape'])
    else:assert row[label+'_shape_d2']==''
    for key in (label+'_pairs',label+'_shape_pairs'):assert int(row[key])==value['pair_counts'][key]
   expected=float(row['real_sim_d2'])/float(row['real_repeat_d2']) if float(row['real_repeat_d2'])>0 else None
   if expected is None:assert row['real_sim_to_real_repeat_ratio']==''
   else:near(float(row['real_sim_to_real_repeat_ratio']),expected)
  with (root/f'{tag}_fold{fold}_condition_joint_rbf.csv').open(newline='') as stream:
   for row in csv.DictReader(stream):
    rbf_count+=1;k=(row['candidate'],int(row['graph_index']));value=accum_rbf.setdefault(k,dict(conditions=set(),sum=0.))
    cond=int(row['condition']);assert cond not in value['conditions'];value['conditions'].add(cond)
    b=band_index[pair,fold];assert row['bandwidth_defined']==b['bandwidth_defined'];near(float(row['bandwidth_squared']),float(b['bandwidth_squared']))
    assert int(row['training_repeat_pairs'])==1440 and int(row['training_conditions'])==96 and float(row['tau_s'])==.005
    if row['bandwidth_defined']=='True':
     assert all(0<=float(row[key])<=1+1e-12 for key in ('real_real_rbf','sim_sim_rbf','real_sim_rbf'))
     near(float(row['joint_rbf_u']),float(row['real_real_rbf'])+float(row['sim_sim_rbf'])-2*float(row['real_sim_rbf']));value['sum']+=float(row['joint_rbf_u'])
    else:assert all(row[key]=='' for key in ('real_real_rbf','sim_sim_rbf','real_sim_rbf','joint_rbf_u'))
  assert len(accum_rbf)==32
  for (candidate,graph),value in accum_rbf.items():
   assert value['conditions']==set(range(96));row=fixed_rbf[pair,fold,candidate,graph]
   if row['bandwidth_defined']=='True':near(float(row['joint_rbf_u']),value['sum']/96)
   else:assert row['joint_rbf_u']==''
assert condition_count==589824 and rbf_count==49152
# TRAINbandwidth independent recomputation from the unbinned raw MAT reference.
raw_cache={};bandwidths_checked=0;raw_graphs_recomputed=0;aliases_checked=0
main=json.loads((report.experiment.OUT/'manifest.json').read_text())
for pair_index,names in enumerate(report.experiment.fit.coarse.PAIRS):
 pair='/'.join(names);tag='_'.join(names);raw=timing.real_population_events(names);raw_cache[pair]=raw
 for fold in range(4):
  name=f'{tag}_fold{fold}_fit.npz';f=report.read_metadata(report.experiment.OUT/name,main['output_fit_sha256'][name]);test=np.isin(raw['group'],report.experiment.fit.coarse.FOLDS[fold]);actual=timing.subset_recordings(raw,test);train=timing.subset_recordings(raw,~test)
  np.testing.assert_array_equal(train['source_rows'],f['train_rows']);np.testing.assert_array_equal(actual['source_rows'],f['test_rows'])
  cells,metadata=timing.collapse_cells(train['measures'],train['condition'],train['group'],train['weights']);values=[]
  for cond in range(96):
   select=[i for i,row in enumerate(metadata) if row['condition']==cond];assert len(select)==6
   for i,j in combinations(select,2):values.append(float(np.mean([timing.squared_distance(cells[i][a],cells[j][a],[.005])[0] for a in (0,1)])))
  assert len(values)==1440;b=band_index[pair,fold];near(float(b['bandwidth_squared']),np.median(values));assert (b['bandwidth_defined']=='True')==(np.median(values)>0);bandwidths_checked+=1
  # Every family/global selection alias must point to its TRAINselected fixed
  # candidate, with no scientific metric recomputed or selected by OUTER.
  mapping={**{'family_'+family:str(f['candidate_names'][int(index)]) for family,index in zip(report.experiment.engine.FAMILIES,f['family_winner_indices'])},'selected':str(f['candidate_names'][int(f['selected_candidate_index'])])}
  for alias,candidate in mapping.items():
   for row in [r for r in summary if r['pair']==pair and int(r['fold'])==fold and r['model']==alias]:
    ref=fixed[pair,fold,candidate,int(row['graph_index']),row['area'],float(row['tau_s'])]
    for key in (*science,'real_sim_shape_d2','real_repeat_shape_d2','sim_repeat_shape_d2','shape_complete_conditions'):assert row[key]==ref[key]
    aliases_checked+=1
   for row in [r for r in rbf_summary if r['pair']==pair and int(r['fold'])==fold and r['model']==alias]:
    ref=fixed_rbf[pair,fold,candidate,int(row['graph_index'])];assert row['joint_rbf_u']==ref['joint_rbf_u'] and row['bandwidth_squared']==ref['bandwidth_squared']
  # Independent pipeline re-evaluation for matchedlocal/globalwinner plus ALL
  #32historical rawgraphs. The main raw audit/hash chain covers other archives.
  p=report.lif.Parameters(**json.loads(f['parameters_json'].item()))
  sources=[]
  for index in sorted({0,int(f['selected_candidate_index'])}):
   path=Path(str(f['archive_paths'][index]));assert sha(path)==str(f['archive_sha256'][index])
   with np.load(path,allow_pickle=False) as archive:
    for graph in range(2):
     prefix=f'outer_graph{graph}_';nprefix=prefix+'network_';measures=timing.population_measures_from_events(p.start_s+archive[prefix+'spike_step']*p.dt_s,archive[prefix+'spike_trial'],archive[prefix+'spike_unit'],192,archive[nprefix+'area'],archive[nprefix+'readout_indices'],raw['observed_counts'])
     sources.append((str(f['candidate_names'][index]),graph,measures))
  hp=report.experiment.regional.OUT/f'{tag}_fold{fold}_local_only_fit.npz';assert sha(hp)==f['parent_regional_fit_sha256'].item()
  with np.load(hp,allow_pickle=False) as old:
   for graph in range(2):
    prefix=f'regional_outer_graph{graph}_';measures=timing.population_measures_from_events(old[prefix+'spike_time_s'],old[prefix+'spike_trial'],old[prefix+'spike_unit'],192,old['area'],old['readout_indices'],raw['observed_counts']);sources.append(('historical_regional',graph,measures))
  for candidate,graph,measures in sources:
   result=timing.evaluate_condition_matched(actual['measures'],measures,actual['condition'],actual['group'],f['sim_conditions'],f['sim_groups'],actual['weights'],f['sim_weights'],required_conditions=np.arange(96))
   for row in result['summary_rows']:
    saved=fixed[pair,fold,candidate,graph,row['area'],row['tau_s']]
    for key in science:near(float(saved[key]),row[key])
   raw_graphs_recomputed+=1
assert bandwidths_checked==16 and aliases_checked==3456
payload=dict(status='PASS',fixed_new_graphs=480,cached_historical_raw_graphs=32,condition_timing_rows=condition_count,condition_rbf_rows=rbf_count,summary_rows=9600,rbf_summary_rows=800,
 train_bandwidths_recomputed=bandwidths_checked,train_pairs_per_bandwidth=1440,selection_alias_metric_rows_exact=aliases_checked,local_selected_historical_raw_graphs_recomputed=raw_graphs_recomputed,
 all_input_output_and_raw_archive_hashes_pass=True,signed_linear_and_count_identity_all_conditions_pass=True,joint_rbf_signed_identity_all_conditions_pass=True,
 historical_full_raw_reference_not5ms=True,matchedlocal_and_historical_guards_distinct=True,empty_shape_coverage_preserved=True,condition_rows_with_incomplete_shape=shape_undefined_rows,
 scope='Exploratory frozen-output timing. JointRBF tests joint feature-distribution differences, not uniquely dependence or connectivity. SignedUvalues retained; no calibrated significance.',script_sha256=m['script_sha256'],audit_source_sha256=sha(__file__))
(root/'raw_validation.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');print(json.dumps(payload,indent=2))
