"""Independent regional TRAIN selection and full vector-simulation cache audit."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from audit_mechanistic_adaptation import sha,close,exact,rates,dispersion,fano_w1,area_curve
from audit_mechanistic_rise import external_profile,peak,train_selection_stats,moments
import mechanistic_lif as lif

ROOT=lif.ROOT
INPUT=ROOT/'results/simulation_network/mechanistic_lif_regional'
PARENT=ROOT/'results/simulation_network/mechanistic_lif_phase_rise'
OUT=ROOT/'results/mechanistic_regional_audit'
NAMES=('global_control','regional')
SOURCE_NAMES=('step','rise5','rise10','advance5_rise5','advance10_rise10')


def band(x):return np.maximum(1.,.1*np.asarray(x))


def audit_file(path,parent_manifest):
    digest=sha(path)
    with np.load(path) as a,np.load(PARENT/path.name) as parent:
        pair=str(a['pair']);fold=int(a['fold']);area=a['area'];nu=len(area)
        assert str(a['parent_phase_rise_fit_sha256'])==parent_manifest['output_fit_sha256'][path.name]==sha(PARENT/path.name)
        exact(a['mechanism_names'],NAMES,'two physical model axes')
        assert str(a['selected_mechanism'])=='regional' and int(a['selected_mechanism_index'])==1
        p=lif.Parameters(**json.loads(a['parameters_json'].item()))
        assert json.loads(a['parameters_json'].item())==json.loads(parent['parameters_json'].item())
        for key in ('real_counts5ms','real_conditions','real_groups','real_weights','sim_conditions','sim_groups','sim_weights','real_train_counts','real_train_conditions','real_train_groups','real_train_weights','sim_train_conditions','sim_train_groups','sim_train_weights','train_graph_seeds','test_graph_seeds','training_seeds','test_seeds','train_inhibitory','test_inhibitory','train_weights_exc_ns','train_weights_inh_ns','test_weights_exc_ns','test_weights_inh_ns','train_rows','test_rows','readout_indices','target_training_moments','target_training_rates'):
            exact(a[key],parent[key],'unchanged design/physical source '+key)
        for encoded in a['model_parameters_json']:assert json.loads(encoded)==json.loads(a['parameters_json'].item())
        reference=int(parent['selected_mechanism_index'])
        assert int(a['global_control_source_index'])==reference and str(a['global_control_source_name'])==SOURCE_NAMES[reference]
        for key in ('all_sim_counts5ms','all_sim_area_psth_hz','all_sim_test_fano','all_sim_test_covariance','all_mechanism_train_counts'):
            exact(a[key][0],parent[key][reference],'global control cached exactly '+key)
        truth=dispersion(parent['real_train_counts'],parent['real_train_conditions'],parent['real_train_groups'],parent['real_train_weights'],area)
        real_curve=area_curve(parent['real_train_counts'],area,parent['real_train_weights']);real_peak=peak(real_curve)
        targets=rates(parent['real_train_counts'],area,parent['real_train_weights'])
        close(targets,a['target_training_rates'],'independent actual TRAIN mean rates')
        cached_stats=[];cached_rates=[];cached_curves=[];base=[]
        parent_journal=json.loads((PARENT/path.name.replace('_fit.npz','_journal.json')).read_text())
        for i in range(5):
            counts=parent['all_mechanism_train_counts'][i]
            stats=[dispersion(c,parent['sim_train_conditions'],parent['sim_train_groups'],parent['sim_train_weights'],area) for c in counts]
            means=np.array([rates(c,area,parent['sim_train_weights']) for c in counts]);curves=np.array([area_curve(c,area,parent['sim_train_weights']) for c in counts])
            distance=float(np.mean([fano_w1(truth['fano'],s['fano'],area) for s in stats]))
            guard=float(parent['guard_reference_fano_w1'])
            eligible=bool(np.all(abs(means.mean(0)-targets)<=band(targets)) and all(np.isfinite(s['fano']).all() for s in stats) and distance<=guard+max(.2,.25*guard))
            assert parent_journal['result']['candidates'][i]['base_eligible']==eligible
            cached_stats.append(stats);cached_rates.append(means);cached_curves.append(curves);base.append(eligible)
        candidates=[];sources=[];fallback=[]
        for j,label in enumerate(('CIP','V3A')):
            take=area==j;ref_w1=float(np.mean([wasserstein_distance(truth['fano'][take][np.isfinite(truth['fano'][take])],s['fano'][take]) for s in cached_stats[reference]]))
            ref_peak=float(np.mean(abs(np.array([peak(c)[j] for c in cached_curves[reference]])-real_peak[j])))
            rows=[]
            for i,name in enumerate(SOURCE_NAMES):
                error=abs(cached_rates[i].mean(0)[[j,j+2]]-targets[[j,j+2]])
                finite=all(np.isfinite(s['fano'][take]).all() for s in cached_stats[i])
                w1=float(np.mean([wasserstein_distance(truth['fano'][take][np.isfinite(truth['fano'][take])],s['fano'][take]) for s in cached_stats[i]])) if finite else 1e6
                timing=float(np.mean(abs(np.array([peak(c)[j] for c in cached_curves[i]])-real_peak[j])))
                rmse=float(np.mean([np.sqrt(np.mean((c[25:,j]-real_curve[25:,j])**2)) for c in cached_curves[i]]))
                closure=bool(np.all(error<=band(targets[[j,j+2]])));fano_guard=bool(w1<=ref_w1+max(.2,.25*ref_w1));time_guard=bool(timing<=ref_peak+1e-10)
                rows.append(dict(pair=pair,fold=fold,area_index=j,area_name=label,source_index=i,source_name=name,source_global_base_eligible=base[i],area_rate_closure_pass=closure,area_fano_valid=bool(finite),
                    area_fano_w1=w1,area_fano_reference_w1=ref_w1,area_fano_guard_pass=fano_guard,area_peak_timing_mae_ms=timing,area_peak_reference_mae_ms=ref_peak,area_peak_guard_pass=time_guard,
                    training_area_psth_rmse_hz=rmse,eligible=bool(base[i] and closure and finite and fano_guard and time_guard)))
            valid=[r for r in rows if r['eligible']]
            chosen=min(valid,key=lambda r:r['training_area_psth_rmse_hz'])['source_index'] if valid else reference
            sources.append(chosen);fallback.append(not bool(valid))
            candidates.extend([dict(r,selected=r['source_index']==chosen,area_fallback=not bool(valid)) for r in rows])
        exact(a['regional_source_indices'],sources,'TRAIN-only independent area source selection')
        exact(a['area_fallback'],fallback,'perarea noeligible fallback flags')
        assert bool(a['no_eligible_candidate'])==bool(any(fallback))
        exact(a['regional_source_names'],[SOURCE_NAMES[i] for i in sources],'regional source labels')
        params=np.array([parent['all_mechanism_parameters'][sources[j],k] for k,j in enumerate((0,1,0,1,0,1))])
        exact(a['regional_parameters'],params,'correct six-current area assembly')
        exact(a['all_mechanism_parameters'][1],params,'regional model parameter map')
        arrivals=parent['arrival_s'][sources];taus=parent['rise_tau_s'][sources]
        exact(a['regional_arrival_s'],arrivals,'perarea physical arrivals');exact(a['regional_rise_tau_s'],taus,'perarea physical rise constants')
        training=a['regional_train_counts']
        for g in range(2):
            for j,source in enumerate(sources):exact(training[g][:,:,area==j],parent['all_mechanism_train_counts'][source,g][:,:,area==j],'production TRAIN counts exactly own source area')
        trainstat=[dispersion(c,a['sim_train_conditions'],a['sim_train_groups'],a['sim_train_weights'],area) for c in training]
        close(a['regional_training_fano'],[s['fano'] for s in trainstat],'physical TRAIN unit Fano')
        close(a['regional_training_covariance'],[s['covariance'] for s in trainstat],'physical TRAIN covariance')
        tr=train_selection_stats(a['real_train_counts'],training,area,a['real_train_weights'])
        close(a['regional_training_psth_rmse_hz'],tr['rmse'],'physical TRAIN joint curve RMSE')
        close(a['regional_training_peak_timing_mae_ms'],tr['timing'],'physical TRAIN widepeak timing')
        close(a['regional_training_area_psth_hz'],tr['curves'],'physical TRAIN population curves')
        # New vector external states must reproduce each chosen scalar source;
        # this is a recurrence audit, not a copied spike model.
        profiles=[external_profile(p,float(arrivals[j]),float(taus[j])) for j in (0,1)]
        close(a['input_times_s'],profiles[0]['times'],'vector input clock')
        for field in ('stimulus','rise','q_exc','q_inh','recruitment','exc_drive','inh_drive'):
            close(a['regional_input_'+field],np.column_stack([pr[field] for pr in profiles]),'independent regional input recurrence '+field,atol=1e-10)
        integrals=np.array([[profiles[j][field][:-1].sum()*p.dt_s for field in ('stimulus','rise','exc_drive','inh_drive')] for j in (0,1)])
        close(a['regional_input_integrals_s'],integrals,'perarea START input charge integrals')
        actual=a['real_counts5ms'].reshape(len(a['real_counts5ms']),75,2,nu).sum(2)
        actual_stats=dispersion(actual,a['real_conditions'],a['real_groups'],a['real_weights'],area);actual_curve=area_curve(actual,area,a['real_weights']);actual_moments=moments(actual,area,a['real_weights'])
        target=a['target_training_moments'];outer=[]
        for g in range(2):
            # All new TRAIN and OUTER raw events are genuine simulator outputs;
            # reconstruct scores and adaptation from every endpoint event.
            for split,ntrial in (('train',576),('outer',192)):
                pre=f'regional_{split}_graph{g}_';step=a[pre+'spike_step'];trial=a[pre+'spike_trial'];unit=a[pre+'spike_unit'];times=a[pre+'spike_time_s']
                close(times,p.start_s+step*p.dt_s,'full regional endpoint timestamps',atol=1e-13)
                assert np.all(a[pre+'spike_pre_reset_mv']>=p.threshold_mv)
                identity=trial.astype(np.int64)*nu+unit;order=np.argsort(identity,kind='stable');same=identity[order][1:]==identity[order][:-1]
                assert np.all(np.diff(step[order])[same]>=int(np.ceil(p.refractory_s/p.dt_s-1e-12))+1)
                first=round((-.25-p.start_s)/p.dt_s);width=round(.005/p.dt_s);bin_id=(step-first)//width;selected=(bin_id>=0)&(bin_id<150)
                fine=np.zeros((ntrial,150,nu),np.int16);np.add.at(fine,(trial[selected],bin_id[selected],unit[selected]),1)
                if split=='train':exact(fine.reshape(576,75,2,nu).sum(2),training[g],'raw generated TRAIN event count reconstruction')
                else:exact(fine,a['sim_counts5ms'][g],'raw generated OUTER event count reconstruction')
                trace=a[pre+'trace_times_s'];ticks=np.rint((trace-p.start_s)/p.dt_s).astype(int)
                expected_w=np.zeros((len(trace),nu));current_w=np.zeros_like(expected_w)
                for u in range(nu):
                    emitted=step[(trial==0)&(unit==u)]
                    for k,t in enumerate(ticks):expected_w[k,u]=25.*np.exp(-(t-emitted[emitted<=t])*p.dt_s/.2).sum()
                    t=ticks[-1]-1;current_w[-1,u]=25.*np.exp(-(t-emitted[emitted<=t])*p.dt_s/.2).sum()
                current_w[:-1]=expected_w[:-1]
                close(expected_w,a[pre+'adaptation_trace_pa'],'regional w from all generated spikes',atol=3e-4)
                final=np.zeros((ntrial,nu));np.add.at(final,(trial,unit),25.*np.exp(-(ticks[-1]-step)*p.dt_s/.2));close(final,a[pre+'final_adaptation_pa'],'all regional trial final w',atol=1e-8)
                for field,stored in (('rise','rise_trace'),('q_exc','q_exc_trace'),('q_inh','q_inh_trace'),('recruitment','recruitment_trace'),('exc_drive','exc_drive_trace'),('inh_drive','inh_drive_trace')):
                    close(a[pre+stored],np.column_stack([pr[field][ticks] for pr in profiles]),'sampled regional state '+field,atol=7e-8)
                drive_steps=ticks.copy();drive_steps[-1]-=1
                exc=np.column_stack([pr['exc_drive'][drive_steps] for pr in profiles])[:,area];inh=np.column_stack([pr['inh_drive'][drive_steps] for pr in profiles])[:,area]
                visual=np.where(a['test_inhibitory' if split=='outer' else 'train_inhibitory'][g][None,:],params[4:6][area]*inh,params[2:4][area]*exc)
                close(visual,a[pre+'visual_current_trace_pa'],'regional physical visual currents',atol=1e-4)
                if split=='outer':
                    for j,source in enumerate(sources):
                        source_pre=f'mechanism{source}_graph{g}_';take=area[unit]==j;source_take=area[parent[source_pre+'full_spike_unit']]==j
                        for field in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
                            exact(a[pre+field][take],parent[source_pre+'full_'+field][source_take],'full OUTER raw event composition by area')
                        for field in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','adaptation_trace_pa'):
                            exact(a[pre+field][:,area==j],parent[source_pre+field][:,area==j],'full OUTER physical state composition by area')
                        reference_noise=parent[source_pre+'current_trace_pa'].astype(float)-parent['all_mechanism_parameters'][source,:2][area]-parent[source_pre+'visual_current_trace_pa']
                        # Add source adaptation to expose the common exogenous OU input.
                        reference_w=parent[source_pre+'adaptation_trace_pa'].astype(float).copy()
                        emitted=parent[source_pre+'full_spike_step'];et=parent[source_pre+'full_spike_trial'];eu=parent[source_pre+'full_spike_unit']
                        for u in range(nu):
                            own=emitted[(et==0)&(eu==u)];t=ticks[-1]-1;reference_w[-1,u]=25.*np.exp(-(t-own[own<=t])*p.dt_s/.2).sum()
                        reference_noise+=reference_w
                        current_noise=a[pre+'current_trace_pa'].astype(float)-params[:2][area]-a[pre+'visual_current_trace_pa']+current_w
                        close(current_noise[:,area==j],reference_noise[:,area==j],'source OU input and negative adaptation sign',atol=3e-4)
            for model in (0,1):
                counts=a['all_sim_counts5ms'][model,g].reshape(192,75,2,nu).sum(2)
                stats=dispersion(counts,a['sim_conditions'],a['sim_groups'],a['sim_weights'],area);curve=area_curve(counts,area,a['sim_weights']);mm=moments(counts,area,a['sim_weights'])
                close(stats['fano'],a['all_sim_test_fano'][model,g],'outer Fano');close(stats['covariance'],a['all_sim_test_covariance'][model,g],'outer covariance');close(curve,a['all_sim_area_psth_hz'][model,g],'outer area curve')
                outer.append(dict(pair=pair,fold=fold,model=NAMES[model],graph_index=g,area_psth_rmse_hz=float(np.sqrt(np.mean((curve[25:]-actual_curve[25:])**2))),fano_distribution_w1=fano_w1(actual_stats['fano'],stats['fano'],area),heldout_window_rmse=float(np.sqrt(np.mean(((mm-actual_moments)/np.maximum(target,5.))**2))),heldout_postwindow_rmse=float(np.sqrt(np.mean(((mm[2:]-actual_moments[2:])/np.maximum(target[2:],5.))**2))),heldout_legacy_postwindow_rmse=float(np.sqrt(np.mean(((mm[4:]-actual_moments[4:])/np.maximum(target[4:],5.))**2))),heldout_onset_rmse=float(np.sqrt(np.mean(((mm[2:4]-actual_moments[2:4])/np.maximum(target[2:4],5.))**2))),heldout_early_late_contrast_rmse=float(np.sqrt(np.mean((((mm[4:6]-mm[8:10])-(actual_moments[4:6]-actual_moments[8:10]))/np.maximum(a['target_training_rates'][2:],5.))**2)))))
        exact(a['sim_counts5ms'],a['all_sim_counts5ms'][1],'selected regional count alias')
        assert bool(a['TRAIN_counts_exact_source_area']) and bool(a['OUTER_full_events_states_exact_source_area'])
        record=json.loads(path.with_name(path.name.replace('_fit.npz','_journal.json')).read_text())
        assert record['output_sha256']==digest and record['parent_sha256']==parent_manifest['output_fit_sha256'][path.name]
        assert record['script_sha256']==sha(ROOT/'analysis/mechanistic_lif_regional.py') and record['protocol_sha256']==sha(ROOT/'simulation_network/mechanistic_regional_protocol_zh.md')
        for old_row in parent_journal['result']['outer']:
            if old_row['model']!='selected':continue
            new_row=next(r for r in record['result']['outer'] if r['model']=='global_control' and r['graph_index']==old_row['graph_index'])
            for field,value in old_row.items():
                if field not in ('model','mechanism'):assert new_row[field]==value,('cached global metric',field)
    assert sha(path)==digest
    return dict(file=path.name,sha256=digest,pair=pair,fold=fold,sources=sources,fallback=fallback,candidates=candidates,outer=outer,regional_train_rmse=tr['rmse'],regional_train_peak_mae=tr['timing'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input-dir',type=Path,default=INPUT);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--final',action='store_true');args=parser.parse_args()
    parent=json.loads((PARENT/'manifest.json').read_text());paths=sorted(args.input_dir.glob('*_fit.npz'))
    if args.final:assert len(paths)==16 and (args.input_dir/'manifest.json').exists()
    records=[audit_file(p,parent) for p in paths if p.with_name(p.name.replace('_fit.npz','_journal.json')).exists()]
    if args.final:
        assert len(records)==16
        manifest=json.loads((args.input_dir/'manifest.json').read_text());assert manifest['rows']==dict(area_candidates=160,outer=96,choices=16,fits=16)
        assert manifest['script_sha256']==sha(ROOT/'analysis/mechanistic_lif_regional.py')
        for p,d in manifest['input_sha256'].items():assert sha(p)==d
        assert manifest['output_fit_sha256']=={r['file']:r['sha256'] for r in records}
        with (args.input_dir/'area_training_candidates.csv').open() as f:table={(r['pair'],int(r['fold']),int(r['area_index']),int(r['source_index'])):r for r in csv.DictReader(f)}
        with (args.input_dir/'outer_metrics.csv').open() as f:outer={(r['pair'],int(r['fold']),r['model'],int(r['graph_index'])):r for r in csv.DictReader(f)}
        with (args.input_dir/'selection.csv').open() as f:selection={(r['pair'],int(r['fold'])):r for r in csv.DictReader(f)}
        assert len(table)==160 and len(outer)==96 and len(selection)==16
        for record in records:
            for row in record['candidates']:
                actual=table[row['pair'],row['fold'],row['area_index'],row['source_index']]
                for field,value in row.items():
                    if isinstance(value,(bool,np.bool_)):assert (actual[field]=='True')==value
                    elif isinstance(value,(int,float)):close(float(actual[field]),value,'area candidate CSV '+field)
                    else:assert actual[field]==value
            choice=selection[record['pair'],record['fold']]
            assert choice['cip_source']==SOURCE_NAMES[record['sources'][0]] and choice['v3a_source']==SOURCE_NAMES[record['sources'][1]]
            assert (choice['area_fallback']=='True')==any(record['fallback'])
            close(float(choice['regional_training_psth_rmse_hz']),record['regional_train_rmse'],'selection TRAIN curve metric')
            close(float(choice['regional_training_peak_timing_mae_ms']),record['regional_train_peak_mae'],'selection TRAIN timing metric')
            for row in record['outer']:
                for name in [row['model']]+(['selected'] if row['model']=='regional' else []):
                    actual=outer[row['pair'],row['fold'],name,row['graph_index']]
                    for field,value in row.items():
                        if field not in ('pair','fold','model','graph_index'):close(float(actual[field]),value,'outer metric CSV '+field)
        with (args.input_dir/'summary.csv').open() as f:summary=list(csv.DictReader(f))
        assert len(summary)==15
        context={'pair','fold','family','mechanism','model','conditional_parent','graph_index','graph_seed','no_eligible_candidate'}
        for row in summary:
            values=[r for r in outer.values() if r['model']==row['model'] and (row['pair']=='all' or r['pair']==row['pair'])]
            close(float(row['no_eligible_fit_fraction']),np.mean([r['no_eligible_candidate']=='True' for r in values]),'summary fallback fraction')
            for field in values[0]:
                if field not in context:close(float(row[field]),np.mean([float(r[field]) for r in values]),'summary '+field)
        execution=json.loads((args.input_dir/'execution_provenance.json').read_text());assert execution['script_sha256']==manifest['script_sha256'] and execution['input_sha256']==manifest['input_sha256']
    args.output_dir.mkdir(parents=True,exist_ok=True);stage='final' if args.final else 'partial'
    result=dict(script_sha256=sha(__file__),stage=stage,all_checks_passed=True,fits=len(records),area_candidates=10*len(records),new_train_runs=2*len(records),new_outer_runs=2*len(records),records=records,
                scope='Independent area TRAIN guards/current-global references/argmins/fallback; real vector-generated TRAIN rawcounts and OUTER fullraw/state exact source-area composition, physical profile/w/current/noise audit, cached global controls and CSV/provenance. No model fits or simulations. ProductionTRAIN source full-events were not saved, so only count comparison to those sources is asserted.')
    (args.output_dir/f'{stage}_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:result[k] for k in ('stage','all_checks_passed','fits','area_candidates','new_train_runs','new_outer_runs')}))


if __name__=='__main__':main()
