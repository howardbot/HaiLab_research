"""Raw-event diagnostics and portable figures for the burst-feedback experiment.

This script never simulates, fits or selects. Provisional full-TRAIN output and
the promoted/fallback final TRAIN source are deliberately kept separate.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import mechanistic_firstlatency_postanalysis as prior
from paired_area_followup import load

ROOT=prior.ROOT
fit=prior.fit
OUT=ROOT/'results/simulation_network/mechanistic_burstfeedback'
DIAG=ROOT/'results/mechanistic_burstfeedback_diagnostics'
T=prior.T
WINDOW_START_MS=np.array([-175,-125,-75,-25,0])
ISI_S=np.array([.001,.002,.005,.010,.020,.050])
MODELS=('firstlatency_control','burst_selected')
COLORS=('#b18445','#19856f')


def read(path):
    with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))


def short_profile(counts,area,weights):
    w=np.asarray(weights,float);w=w/w.sum();result=[]
    for a in (0,1):
        x=counts[:,:,area==a]
        result.append(np.stack([np.einsum('r,rwu->w',w,stat)/x.shape[2] for stat in (x>=1,x>=2,x)],axis=-1))
    return np.asarray(result)


def raw_statistics(archive,p,prefix,n_trials,area,weights):
    nobs=len(area);step=archive[prefix+'spike_step'];unit=archive[prefix+'spike_unit'];trial=archive[prefix+'spike_trial']
    np.testing.assert_array_equal(archive[prefix+'network_readout_indices'],np.arange(nobs))
    first=np.full((n_trials,nobs),np.inf);start=round(-p.start_s/p.dt_s);end=round((.5-p.start_s)/p.dt_s)
    take=(unit<nobs)&(step>=start)&(step<end)
    np.minimum.at(first,(trial[take],unit[take]),p.start_s+step[take]*p.dt_s)
    counts=np.zeros((n_trials,5,nobs),int)
    for k,left in enumerate(WINDOW_START_MS):
        lo=round((left/1000-p.start_s)/p.dt_s);hi=round(((left+25)/1000-p.start_s)/p.dt_s)
        take=(unit<nobs)&(step>=lo)&(step<hi);np.add.at(counts[:,k],(trial[take],unit[take]),1)
    good=unit<nobs;u=unit[good];tr=trial[good];st=step[good];key=tr*nobs+u;order=np.lexsort((st,key))
    u=u[order];tr=tr[order];st=st[order];key=key[order];same=np.diff(key)==0
    left=st[:-1][same];right=st[1:][same];intervals=(right-left)*p.dt_s;ga=area[u[1:][same]];gw=np.asarray(weights)[tr[1:][same]]
    isi={}
    for name,a,b in (('pre',-.25,0.),('post',0.,.5)):
        lo=round((a-p.start_s)/p.dt_s);hi=round((b-p.start_s)/p.dt_s);within=(left>=lo)&(right<hi);values=[]
        for region in (0,1):
            take=within&(ga==region);w=gw[take];g=intervals[take]
            values.append(np.sum(w[:,None]*(g[:,None]<ISI_S-1e-12),axis=0)/w.sum() if w.sum()>0 else np.full(len(ISI_S),np.nan))
        isi[name]=np.asarray(values)
    return dict(first=first,cdf=prior.cdf(first,area,weights),counts=counts,cluster=short_profile(counts,area,weights),isi=isi)


def real_isi(names,design):
    n=len(design['group']);result={name:(np.zeros((n,2,len(ISI_S))),np.zeros((n,2))) for name in ('pre','post')};offset=0
    for name in names:
        session=load(name);assert session['sha256']==design['sources'][name]
        for row,source in enumerate(design['source_rows']):
            anchor=session['ev'][118][source]
            for unit,values in enumerate(session['spikes'][source]):
                ticks=np.rint((values-anchor)*30000).astype(np.int64);area=design['area'][offset+unit]
                for key,lo,hi in (('pre',-7500,0),('post',0,15000)):
                    g=np.diff(ticks[(ticks>=lo)&(ticks<hi)]);num,den=result[key]
                    num[row,area]+=(g[:,None]<np.rint(ISI_S*30000).astype(int)).sum(0);den[row,area]+=len(g)
        offset+=len(session['labels'])
    return result


def real_statistics(design,first,isi,mask):
    weights=prior.helpers.balanced_weights(design['condition'][mask],design['group'][mask],design['weights'][mask])
    counts=np.stack([design['fine_counts5ms'][mask,int((left+250)/5):int((left+275)/5)].sum(1) for left in WINDOW_START_MS],axis=1)
    values={}
    for key,(num,den) in isi.items():values[key]=np.einsum('r,rak->ak',weights,num[mask])/(weights@den[mask])[:,None]
    return dict(cdf=prior.cdf(first[mask],design['area'],weights),cluster=short_profile(counts,design['area'],weights),isi=values)


def append_rows(context,real,sim,first_rows,cluster_rows,isi_rows):
    for a,name in enumerate(('CIP','V3A')):
        for k,t in enumerate(T):first_rows.append(dict(context,area=name,threshold_s=float(t),real_cdf=float(real['cdf'][a,k]),sim_cdf=float(sim['cdf'][a,k]),signed_sim_minus_real=float(sim['cdf'][a,k]-real['cdf'][a,k])))
        for k,left in enumerate(WINDOW_START_MS):cluster_rows.append(dict(context,area=name,window_start_ms=int(left),
            real_any=float(real['cluster'][a,k,0]),sim_any=float(sim['cluster'][a,k,0]),real_two_plus=float(real['cluster'][a,k,1]),sim_two_plus=float(sim['cluster'][a,k,1]),
            real_mean_count=float(real['cluster'][a,k,2]),sim_mean_count=float(sim['cluster'][a,k,2])))
        for phase in ('pre','post'):
            for k,t in enumerate(ISI_S):isi_rows.append(dict(context,area=name,phase=phase,threshold_ms=float(t*1000),real_cdf=float(real['isi'][phase][a,k]),sim_cdf=float(sim['isi'][phase][a,k])))


def mean(rows,key):return float(np.mean([float(r[key]) for r in rows]))


def main():
    mp=OUT/'manifest.json';manifest=json.loads(mp.read_text());assert manifest['status']=='complete' and manifest['rows']['fits']==16
    assert len(manifest['raw_output_sha256'])==16 and len(manifest['inner_output_sha256'])==64 and len(manifest['provisional_train_output_sha256'])==16
    keys=('pair','fold','area','parameters_json','variant_names','archive_paths','archive_sha256','archive_is_cached',
        'provisional_candidate_index','selected_candidate_index','provisional_feedback_jump_pa','feedback_jump_pa','promotion_required','promotion_pass','promotion_primary_delta','final_train_source',
        'final_train_archive_path','final_train_archive_sha256','final_train_archive_prefixes','provisional_train_archive_path','provisional_train_archive_sha256',
        'inner_archive_paths','inner_archive_sha256','inner_settings_json','inner_statistics_json','promotion_statistics_json','final_training_statistics_json',
        'train_rows','test_rows','inner_val_groups','sim_conditions','sim_groups','sim_weights','sim_train_conditions','sim_train_groups','sim_train_weights',
        'inner_sim_conditions','inner_sim_groups','inner_sim_weights','all_outer_first_times_s','all_outer_first_cdf','all_outer_short_window_counts','all_outer_cluster_profile',
        'all_training_first_times_s','all_training_first_cdf','all_training_short_window_counts','all_training_cluster_profile','outer_real_first_cdf','outer_real_cluster_profile')
    records=[];archives={};new={};inners={};provisionals={}
    paths=[Path(__file__),Path(prior.__file__),Path(prior.helpers.__file__),mp,*map(Path,manifest['input_sha256'])]
    paths.extend(OUT/name for name in ('outer_metrics.csv','inner_candidates.csv','provisional_training.csv','final_training.csv','selection.csv'))
    for filename,digest in sorted(manifest['output_fit_sha256'].items()):
        path=OUT/filename;assert fit.sha(path)==digest;paths.append(path)
        with np.load(path,allow_pickle=False) as z:f={k:z[k].copy() for k in keys}
        assert tuple(map(str,f['variant_names']))==MODELS;np.testing.assert_array_equal(f['archive_is_cached'],[True,False]);records.append(f)
        for ap,sh in zip(f['archive_paths'],f['archive_sha256']):archives[str(ap)]=str(sh)
        new[str(Path(str(f['archive_paths'][1])).resolve())]=str(f['archive_sha256'][1])
        for ap,sh in zip(f['inner_archive_paths'],f['inner_archive_sha256']):archives[str(ap)]=str(sh);inners[str(Path(str(ap)).resolve())]=str(sh)
        for pathkey,shkey in (('final_train_archive_path','final_train_archive_sha256'),('provisional_train_archive_path','provisional_train_archive_sha256')):archives[str(f[pathkey])]=str(f[shkey])
        provisionals[str(Path(str(f['provisional_train_archive_path'])).resolve())]=str(f['provisional_train_archive_sha256'])
    for actual,field in ((new,'raw_output_sha256'),(inners,'inner_output_sha256'),(provisionals,'provisional_train_output_sha256')):
        assert actual=={str((OUT/name).resolve()):digest for name,digest in manifest[field].items()}
    paths.extend(map(Path,archives));paths=list(dict.fromkeys(paths));hashes={str(p):fit.sha(p) for p in paths}
    for p,d in manifest['input_sha256'].items():assert hashes[p]==d
    for p,d in archives.items():assert hashes[p]==d
    if DIAG.exists() and any(DIAG.iterdir()):raise ValueError('New empty diagnostic directory required')
    DIAG.mkdir(parents=True,exist_ok=True)
    first_rows=[];cluster_rows=[];isi_rows=[];metrics_rows=[];case_rows=[];inner_rows=[];designs={};max_difference=0.;outer_checked=0
    outer=read(OUT/'outer_metrics.csv');outer_index={(r['pair'],int(r['fold']),r['model'],int(r['graph_index'])):r for r in outer}
    for f in records:
        pair=str(f['pair']);fold=int(f['fold']);names=tuple(pair.split('/'));area=f['area'];p=prior.helpers.lif.Parameters(**json.loads(f['parameters_json'].item()))
        if pair not in designs:
            d=fit.real_data(names)
            for name,digest in d['sources'].items():assert manifest['mat_sha256'][name]==digest
            first,_=prior.helpers.real_first_and_counts(names,d);designs[pair]=(d,first,real_isi(names,d))
        design,first,ri=designs[pair];test=np.isin(design['group'],fit.coarse.FOLDS[fold]);train=~test;inner=train&np.isin(design['group'],f['inner_val_groups'])
        np.testing.assert_array_equal(design['source_rows'][test],f['test_rows']);np.testing.assert_array_equal(design['source_rows'][train],f['train_rows'])
        real={name:real_statistics(design,first,ri,mask) for name,mask in (('outer',test),('train',train),('inner',inner))}
        weights={name:prior.helpers.balanced_weights(f[stem+'conditions'],f[stem+'groups'],f[stem+'weights']) for name,stem in (('outer','sim_'),('train','sim_train_'),('inner','inner_sim_'))}
        cache={}
        def obtain(path,prefix,scope):
            key=(str(path),prefix,scope)
            if key not in cache:
                with np.load(str(path),allow_pickle=False) as archive:cache[key]=raw_statistics(archive,p,prefix,192 if scope in ('outer','inner') else 576,area,weights[scope])
            return cache[key]
        def add(sim,scope,model,graph,feedback):
            context=dict(pair=pair,fold=fold,scope=scope,model=model,graph_index=graph,feedback_jump_pa=float(feedback))
            target=real['train' if scope=='provisional_train' else scope];append_rows(context,target,sim,first_rows,cluster_rows,isi_rows)
            values=prior.first_errors(sim['cdf'],target['cdf']);delta=abs(sim['cluster'][...,1]-target['cluster'][...,1])
            values.update(cluster_mae=float(delta[:,:4].mean()),cluster_post25_mae=float(delta[:,4].mean()))
            metrics_rows.append(dict(context,**values));return values
        for mi,(model,ap) in enumerate(zip(MODELS,f['archive_paths'])):
            for graph in range(2):
                sim=obtain(ap,f'outer_graph{graph}_','outer');values=add(sim,'outer',model,graph,f['feedback_jump_pa'][mi])
                np.testing.assert_array_equal(sim['first'],f['all_outer_first_times_s'][mi,graph]);np.testing.assert_array_equal(sim['counts'].transpose(0,2,1),f['all_outer_short_window_counts'][mi,graph])
                for a,b in ((sim['cdf'],f['all_outer_first_cdf'][mi,graph]),(sim['cluster'],f['all_outer_cluster_profile'][mi,graph]),(real['outer']['cdf'],f['outer_real_first_cdf']),(real['outer']['cluster'],f['outer_real_cluster_profile'])):np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)
                row=outer_index[pair,fold,model,graph]
                for key,value in values.items():difference=abs(value-float(row[key]));max_difference=max(max_difference,difference);assert difference<1e-11,(pair,fold,key)
                outer_checked+=1
                train_path=f['archive_paths'][0] if mi==0 else f['final_train_archive_path'];prefix=f'train_graph{graph}_' if mi==0 else str(f['final_train_archive_prefixes'][graph])
                trained=obtain(train_path,prefix,'train');add(trained,'train',model,graph,f['feedback_jump_pa'][mi])
                np.testing.assert_array_equal(trained['first'],f['all_training_first_times_s'][mi,graph]);np.testing.assert_array_equal(trained['counts'].transpose(0,2,1),f['all_training_short_window_counts'][mi,graph])
                np.testing.assert_allclose(trained['cdf'],f['all_training_first_cdf'][mi,graph],rtol=1e-12,atol=1e-12);np.testing.assert_allclose(trained['cluster'],f['all_training_cluster_profile'][mi,graph],rtol=1e-12,atol=1e-12)
        settings=json.loads(f['inner_settings_json'].item());rows=json.loads(f['inner_statistics_json'].item())
        for index,(ap,row) in enumerate(zip(f['inner_archive_paths'],rows)):
            inner_rows.append(dict(pair=pair,fold=fold,candidate_index=index,**row))
            for graph in range(2):sim=obtain(ap,f'graph{graph}_','inner');add(sim,'inner',f'candidate_{index}',graph,settings[index]['feedback_jump_pa'])
        for graph in range(2):sim=obtain(f['provisional_train_archive_path'],f'train_graph{graph}_','train');add(sim,'provisional_train','provisional',graph,f['provisional_feedback_jump_pa'])
        case_rows.append(dict(pair=pair,fold=fold,provisional_feedback_jump_pa=float(f['provisional_feedback_jump_pa']),final_feedback_jump_pa=float(f['feedback_jump_pa'][1]),
            promotion_required=bool(f['promotion_required']),promotion_pass=bool(f['promotion_pass']),promotion_primary_delta=float(f['promotion_primary_delta']),final_train_source=str(f['final_train_source']),
            inner_rows=rows,promotion_rows=json.loads(f['promotion_statistics_json'].item()),final_training_rows=json.loads(f['final_training_statistics_json'].item())))
        print(json.dumps(dict(status='burstfeedback_report_case',pair=pair,fold=fold)),flush=True)
    assert outer_checked==64
    for name,rows in (('first_cdf',first_rows),('cluster_profiles',cluster_rows),('isi_profiles',isi_rows),('raw_metrics',metrics_rows)):fit.write(DIAG/f'{name}.csv',rows)
    scientific=('first_early_mae','first_legacy_mae','first_full_mae','first_cond25_mae','first_no_spike_mae','cluster_mae','cluster_post25_mae',
        'mmd','area_psth_rmse_hz','covariance_error','real_cross_r','sim_cross_r','fano_distribution_w1','isi_cdf_mae','peak_amplitude_error','peak_time_error_ms','postpeak_error')
    summary=dict(cases=case_rows,inner_rows=inner_rows,outer_summary={m:{k:mean([r for r in outer if r['model']==m],k) for k in scientific} for m in MODELS})
    (DIAG/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    draw(first_rows,cluster_rows,isi_rows,metrics_rows,case_rows)
    for p,digest in hashes.items():assert fit.sha(p)==digest,p
    validation=dict(status='PASS',outer_raw_graphs_recomputed=outer_checked,outer_cdf_probabilities=12800,outer_metric_scalars_checked=outer_checked*7,max_abs_difference=max_difference,
        final_train_source_mapping_verified=True,raw_first_times_short_counts_and_profiles_exact=True,inner_provisional_and_final_separated=True,
        scope='Raw events only; no model runs, fitting, threshold changes or OUTER selection. Frozen independent first-CDF helper; raw integer-step short windows and per-unit/trial ISI. Synthetic and real cells not paired.')
    (DIAG/'raw_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    artifacts={p.name:fit.sha(p) for p in DIAG.iterdir() if p.is_file()}
    (DIAG/'manifest.json').write_text(json.dumps(dict(status='complete',script_sha256=fit.sha(__file__),source_sha256={str(Path(__file__).resolve()):fit.sha(__file__)},input_sha256=hashes,artifact_sha256=artifacts,validation=validation),indent=2)+'\n')
    print(json.dumps(validation),flush=True)


def draw(first,clusters,isi,metrics,cases):
    fig,axes=plt.subplots(2,2,figsize=(10.2,6.8),constrained_layout=True)
    for col,area in enumerate(('CIP','V3A')):
        for model,color,label in zip(MODELS,COLORS,('Previous selected','Promoted feedback')):
            take=[r for r in first if r['scope']=='outer' and r['model']==model and r['area']==area];times=sorted({r['threshold_s'] for r in take if r['threshold_s']<=.15+1e-12});x=np.array(times)*1000
            axes[0,col].plot(x,[mean([r for r in take if r['threshold_s']==t],'sim_cdf') for t in times],color=color,lw=1.7,label=label)
            axes[1,col].plot(x,[100*mean([r for r in take if r['threshold_s']==t],'signed_sim_minus_real') for t in times],color=color,lw=1.7,label=label)
            if model==MODELS[0]:axes[0,col].plot(x,[mean([r for r in take if r['threshold_s']==t],'real_cdf') for t in times],color='#20313d',lw=1.8,label='Recording')
        axes[0,col].set(title=area,ylabel='First post-anchor spike CDF',ylim=(0,1));axes[1,col].set(xlabel='Time from recorded event (ms)',ylabel='Simulated minus recorded (pp)')
        axes[1,col].axhline(0,color='#8a959c',lw=.7)
        for ax in axes[:,col]:ax.axvline(25,color='#8a959c',ls=':',lw=.7);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
    axes[0,0].legend(frameon=False,fontsize=8)
    promoted=sum(c['promotion_pass'] for c in cases)
    fig.suptitle(f'Spike-triggered biphasic feedback: {promoted}/16 cases promoted before OUTER\nFirst-spike distributions include spontaneous activity; real and simulated cells are not paired',fontsize=11,weight='bold')
    fig.savefig(DIAG/'burstfeedback_first_cdf.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(11.5,6.4),constrained_layout=True)
    labels=('P(at least one spike)','P(at least two spikes)','Mean spike count');keys=('any','two_plus','mean_count')
    for row,scope in enumerate(('train','outer')):
        for col,(key,title) in enumerate(zip(keys,labels)):
            ax=axes[row,col];x=np.arange(2);width=.25
            for j,(model,color,label) in enumerate(zip(MODELS,COLORS,('Previous selected','Promoted feedback'))):
                values=[]
                for a in ('CIP','V3A'):
                    take=[r for r in clusters if r['scope']==scope and r['model']==model and r['area']==a and r['window_start_ms']<0];values.append(mean(take,'sim_'+key))
                ax.bar(x+(j-.5)*width,values,width,color=color,label=label)
                if j==0:ax.plot(x,[mean([r for r in clusters if r['scope']==scope and r['model']==model and r['area']==a and r['window_start_ms']<0],'real_'+key) for a in ('CIP','V3A')],color='#20313d',marker='o',ls='none',label='Recording')
            ax.set(title=f'{scope.upper()}: {title}',xticks=x,xticklabels=['CIP','V3A'],ylim=(0,None));ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axes[0,0].legend(frameon=False,fontsize=7)
    fig.suptitle('Spontaneous short-window count profiles\nFour fixed 25 ms windows at -175, -125, -75, -25 ms; per-case probabilities before averaging\nTRAIN uses effective promoted or cached fallback source, not rejected provisional output',fontsize=10.5,weight='bold')
    fig.savefig(DIAG/'burstfeedback_short_windows.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11.7,4.3),constrained_layout=True)
    for jump,color in zip((0.,50.,100.,150.),('#8b9ba5','#4386b2','#b88b42','#19856f')):
        take=[r for r in metrics if r['scope']=='inner' and r['feedback_jump_pa']==jump]
        axes[0].bar(jump,100*mean(take,'first_early_mae'),width=30,color=color)
        c=[r for r in clusters if r['scope']=='inner' and r['feedback_jump_pa']==jump and r['window_start_ms']<0]
        axes[1].bar(jump,100*mean(c,'sim_two_plus'),width=30,color=color)
        s=[r for r in isi if r['scope']=='inner' and r['feedback_jump_pa']==jump and r['phase']=='pre' and r['threshold_ms']==10.]
        axes[2].bar(jump,100*mean(s,'sim_cdf'),width=30,color=color)
    for ax,title,ylabel in zip(axes,('First-spike timing error','Spontaneous short-window clustering','Spontaneous short ISIs'),('Early CDF MAE (pp)','P(at least two spikes) (%)','Fraction of ISIs <10 ms (%)')):
        ax.set(title=title,xlabel='Fast post-spike jump b (pA)',ylabel=ylabel,xticks=[0,50,100,150]);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    base=[r for r in clusters if r['scope']=='inner' and r['feedback_jump_pa']==0 and r['window_start_ms']<0];axes[1].axhline(100*mean(base,'real_two_plus'),color='#20313d',ls='--',label='Recording')
    base=[r for r in isi if r['scope']=='inner' and r['feedback_jump_pa']==0 and r['phase']=='pre' and r['threshold_ms']==10.];axes[2].axhline(100*mean(base,'real_cdf'),color='#20313d',ls='--',label='Recording')
    axes[1].legend(frameon=False,fontsize=8);axes[2].legend(frameon=False,fontsize=8)
    fig.suptitle('All four fixed candidates: raw INNER events, including ineligible candidates\nDose response is descriptive; only the prespecified two-stage selection determines OUTER output',fontsize=11,weight='bold')
    fig.savefig(DIAG/'burstfeedback_inner_dose.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(9.6,6.8),constrained_layout=True)
    for row,phase in enumerate(('pre','post')):
        for col,area in enumerate(('CIP','V3A')):
            ax=axes[row,col]
            for model,color,label in zip(MODELS,COLORS,('Previous selected','Promoted feedback')):
                take=[r for r in isi if r['scope']=='outer' and r['phase']==phase and r['model']==model and r['area']==area];x=sorted({r['threshold_ms'] for r in take})
                ax.plot(x,[100*mean([r for r in take if r['threshold_ms']==t],'sim_cdf') for t in x],color=color,marker='o',label=label)
                if model==MODELS[0]:ax.plot(x,[100*mean([r for r in take if r['threshold_ms']==t],'real_cdf') for t in x],color='#20313d',marker='o',label='Recording')
            ax.set(title=f'{area}: {phase}',xlabel='ISI threshold (ms)',ylabel='Fraction of intervals (%)',xscale='log',xticks=[1,2,5,10,20,50],xticklabels=['1','2','5','10','20','50']);ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15)
    axes[0,0].legend(frameon=False,fontsize=8);fig.suptitle('Short inter-spike intervals within the same unit and trial\nPre: -250 to 0 ms; post: 0 to 500 ms; intervals crossing window boundaries excluded\nFrozen 2 ms refractory period limits the attainable short-ISI distribution',fontsize=10.5,weight='bold')
    fig.savefig(DIAG/'burstfeedback_isi.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()
