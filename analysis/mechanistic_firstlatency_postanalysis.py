"""Independent raw first-spike/baseline diagnostics of frozen firstlatency outputs.

No simulator, fitting or selection. Only the cached resource control and the
new physically simulated final selection are evaluated. Earlier score units
are not mixed with the direct first-spike objective.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wasserstein_distance

import mechanistic_factorial_timing_report as helpers
import mechanistic_resourcebalance_validation as response

fit=helpers.fit
ROOT=helpers.lif.ROOT
OUT=ROOT/'results/simulation_network/mechanistic_firstlatency'
ANALYSIS=ROOT/'results/mechanistic_firstlatency_diagnostics'
T=np.arange(1,101)*.005
LEGACY=np.array([4,9,14,19,29,39,59,99])
MODELS=('resource_control','latency_selected')
COLORS=('#b18445','#19856f')


def read(path):
    with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))


def cdf(first,area,weights):
    """Independent equal-area unit probabilities on the fixed 100 thresholds."""
    w=np.asarray(weights,float);w=w/w.sum();answer=[]
    for a in (0,1):
        x=first[:,area==a]
        answer.append(np.array([sum(w[i]*np.count_nonzero(x[i]<=t+1e-12)/x.shape[1] for i in range(len(w))) for t in T]))
    return np.asarray(answer)


def first_errors(generated,recorded):
    error=abs(generated-recorded)
    c=(generated[:,5:30]-generated[:,4:5])/(1-generated[:,4:5])
    r=(recorded[:,5:30]-recorded[:,4:5])/(1-recorded[:,4:5])
    return dict(first_early_mae=float(error[:,:30].mean()),first_legacy_mae=float(error[:,LEGACY].mean()),
        first_full_mae=float(error.mean()),first_no_spike_mae=float(error[:,-1].mean()),first_cond25_mae=float(abs(c-r).mean()))


def events(archive,p,prefix,n_trials,n_observed):
    u=archive[prefix+'spike_unit'];tr=archive[prefix+'spike_trial'];time=p.start_s+archive[prefix+'spike_step']*p.dt_s
    take=(u<n_observed)&(time>=0)&(time<.5);first=np.full((n_trials,n_observed),np.inf);np.minimum.at(first,(tr[take],u[take]),time[take])
    baseline=(u<n_observed)&(time>=-.25)&(time<0);counts=np.zeros((n_trials,n_observed));np.add.at(counts,(tr[baseline],u[baseline]),1)
    windows=[]
    for start in (-.1,-.075,-.05,-.025,0.):
        take=(u<n_observed)&(time>=start-1e-12)&(time<start+.025-1e-12)
        x=np.zeros((n_trials,n_observed));np.add.at(x,(tr[take],u[take]),1);windows.append(x)
    return first,counts,np.stack(windows,axis=1)


def unit_rate_metrics(recorded,generated,area):
    rows=[]
    for a,name in enumerate(('CIP','V3A')):
        r=recorded[area==a];s=generated[area==a]
        rows.append(dict(area=name,real_mean_hz=float(r.mean()),sim_mean_hz=float(s.mean()),
            real_between_unit_sd_hz=float(r.std()),sim_between_unit_sd_hz=float(s.std()),
            real_between_unit_cv=float(r.std()/r.mean()),sim_between_unit_cv=float(s.std()/s.mean()),
            baseline_unit_rate_w1_hz=float(wasserstein_distance(r,s))))
    return rows


def metadata(path,digest):
    assert fit.sha(path)==digest
    keys=('pair','fold','area','parameters_json','variant_names','archive_paths','archive_sha256','archive_is_cached',
        'selected_candidate_index','inner_settings_json','inner_statistics_json','final_training_statistics_json',
        'train_rows','test_rows','sim_conditions','sim_groups','sim_weights','sim_train_conditions','sim_train_groups','sim_train_weights',
        'all_outer_first_cdf','all_outer_real_first_cdf','all_outer_first_times_s','all_training_baseline_unit_rates_hz')
    with np.load(path,allow_pickle=False) as saved:return {key:saved[key].copy() for key in keys}


def main():
    mp=OUT/'manifest.json';manifest=json.loads(mp.read_text());assert manifest['status']=='complete' and manifest['rows']['fits']==16
    assert len(manifest['output_fit_sha256'])==16 and len(manifest['raw_output_sha256'])==16 and len(manifest['inner_output_sha256'])==144
    paths=[Path(__file__),Path(helpers.__file__),Path(response.__file__),mp,*map(Path,manifest['input_sha256']),
        *[OUT/name for name in ('outer_metrics.csv','inner_candidates.csv','final_training.csv','selection.csv')]]
    records=[];new={};allarchives={}
    for filename,digest in sorted(manifest['output_fit_sha256'].items()):
        path=OUT/filename;f=metadata(path,digest);records.append((path,f));paths.append(path)
        assert tuple(map(str,f['variant_names']))==MODELS;np.testing.assert_array_equal(f['archive_is_cached'],[True,False])
        for ap,sh,cached in zip(f['archive_paths'],f['archive_sha256'],f['archive_is_cached']):
            allarchives[str(ap)]=str(sh)
            if not cached:new[str(Path(str(ap)).resolve())]=str(sh)
    assert new=={str((OUT/k).resolve()):v for k,v in manifest['raw_output_sha256'].items()}
    paths.extend(map(Path,allarchives));paths=list(dict.fromkeys(paths));hashes={str(p):fit.sha(p) for p in paths}
    for p,d in manifest['input_sha256'].items():assert hashes[p]==d
    for p,d in allarchives.items():assert hashes[p]==d
    if ANALYSIS.exists() and any(ANALYSIS.iterdir()):raise ValueError('New empty diagnostic output directory required')
    ANALYSIS.mkdir(parents=True,exist_ok=True)
    errors=[];curves=[];baseline=[];choices=[];inner=[];shape=[];population=[];clustering=[];checked=0
    mainrows=read(OUT/'outer_metrics.csv');mainindex={(r['pair'],int(r['fold']),r['model'],int(r['graph_index'])):r for r in mainrows}
    maxerror=0.;designs={}
    for path,f in records:
        pair=str(f['pair']);fold=int(f['fold']);names=tuple(pair.split('/'));area=f['area'];nobs=len(area)
        if pair not in designs:
            design=fit.real_data(names)
            for name,digest in design['sources'].items():assert manifest['mat_sha256'][name]==digest
            first,counts=helpers.real_first_and_counts(names,design);designs[pair]=(design,first,counts)
        design,rfirst,_=designs[pair];test=np.isin(design['group'],fit.coarse.FOLDS[fold]);train=~test
        np.testing.assert_array_equal(design['source_rows'][test],f['test_rows']);np.testing.assert_array_equal(design['source_rows'][train],f['train_rows'])
        realw=helpers.balanced_weights(design['condition'][test],design['group'][test],design['weights'][test]);realcdf=cdf(rfirst[test],area,realw)
        trainw=helpers.balanced_weights(design['condition'][train],design['group'][train],design['weights'][train]);rbase=trainw@design['binned_counts'][train,:25].sum(1)/.25
        rwindows=np.stack([design['fine_counts5ms'][train,start:start+5].sum(1) for start in (30,35,40,45,50)],axis=1)
        sw=helpers.balanced_weights(f['sim_conditions'],f['sim_groups'],f['sim_weights']);stw=helpers.balanced_weights(f['sim_train_conditions'],f['sim_train_groups'],f['sim_train_weights'])
        p=helpers.lif.Parameters(**json.loads(f['parameters_json'].item()));settings=json.loads(f['inner_settings_json'].item());index=int(f['selected_candidate_index'])
        finals=json.loads(f['final_training_statistics_json'].item());choices.append(dict(pair=pair,fold=fold,candidate_index=index,setting=settings[index],final_selected=finals[1]))
        for index,row in enumerate(json.loads(f['inner_statistics_json'].item())):inner.append(dict(pair=pair,fold=fold,candidate_index=index,**row))
        for mi,(model,ap) in enumerate(zip(MODELS,f['archive_paths'])):
            with np.load(str(ap),allow_pickle=False) as archive:
                for graph in range(2):
                    prefix=f'outer_graph{graph}_';sf,_,_=events(archive,p,prefix,192,nobs);simcdf=cdf(sf,area,sw);values=first_errors(simcdf,realcdf)
                    np.testing.assert_array_equal(archive[prefix+'network_readout_indices'],np.arange(nobs))
                    np.testing.assert_array_equal(sf,f['all_outer_first_times_s'][mi,graph])
                    np.testing.assert_allclose(simcdf,f['all_outer_first_cdf'][mi,graph],rtol=1e-12,atol=1e-12)
                    np.testing.assert_allclose(realcdf,f['all_outer_real_first_cdf'][mi],rtol=1e-12,atol=1e-12)
                    context=dict(pair=pair,fold=fold,model=model,graph_index=graph);errors.append(dict(context,**values))
                    persisted=mainindex[pair,fold,model,graph]
                    for key,value in values.items():maxerror=max(maxerror,abs(value-float(persisted[key])));np.testing.assert_allclose(value,float(persisted[key]),rtol=1e-10,atol=1e-12)
                    for a,name in enumerate(('CIP','V3A')):
                        for k,t in enumerate(T):curves.append(dict(context,area=name,threshold_s=float(t),real_cdf=float(realcdf[a,k]),sim_cdf=float(simcdf[a,k]),signed_sim_minus_real=float(simcdf[a,k]-realcdf[a,k])))
                    _,bc,swindows=events(archive,p,f'train_graph{graph}_',576,nobs);sbase=stw@bc/.25
                    np.testing.assert_allclose(sbase,f['all_training_baseline_unit_rates_hz'][mi,graph],rtol=1e-12,atol=1e-12)
                    baseline.extend(dict(context,**row) for row in unit_rate_metrics(rbase,sbase,area));checked+=1
                    for a,name in enumerate(('CIP','V3A')):
                        for wi,start in enumerate((-.1,-.075,-.05,-.025,0.)):
                            r=rwindows[:,wi,area==a];s=swindows[:,wi,area==a]
                            clustering.append(dict(context,area=name,window_start_s=start,
                                real_mean_count=float(np.mean(trainw@r)),sim_mean_count=float(np.mean(stw@s)),
                                real_any_spike=float(np.mean(trainw@(r>=1))),sim_any_spike=float(np.mean(stw@(s>=1))),
                                real_two_plus_spikes=float(np.mean(trainw@(r>=2))),sim_two_plus_spikes=float(np.mean(stw@(s>=2)))))
                # Saved fine counts are independently mapped by the physical audit.
                draws=archive['outer_counts5ms'];real=design['binned_counts'][test]
                rc=fit.area_curves(real,area,design['weights'][test]);gc=np.array([fit.area_curves(draw.reshape(len(draw),75,2,nobs).sum(2),area,f['sim_weights']) for draw in draws])
                shp=response.response_shape(np.repeat(rc,2,axis=0),np.repeat(gc,2,axis=1));shape.append(dict(pair=pair,fold=fold,model=model,**shp))
                for t in range(75):
                    for a,name in enumerate(('CIP','V3A')):population.append(dict(pair=pair,fold=fold,model=model,area=name,time_ms=-245+10*t,real_hz=float(rc[t,a]),sim_hz=float(gc[:,t,a].mean())))
        print(json.dumps(dict(status='firstlatency_diagnostic_case',pair=pair,fold=fold)),flush=True)
    assert checked==64
    for name,rows in (('first_metrics',errors),('first_cdf',curves),('baseline_dispersion',baseline),('train_clustering',clustering),('response_shape',shape),('population_curves',population)):fit.write(ANALYSIS/f'{name}.csv',rows)
    def avg(rows,keys):return {k:float(np.mean([r[k] for r in rows])) for k in keys}
    summary={}
    for model in MODELS:
        er=[r for r in errors if r['model']==model];sh=[r for r in shape if r['model']==model]
        summary[model]=dict(first=avg(er,tuple(first_errors(np.zeros((2,100)),np.zeros((2,100))))),
            shape=avg(sh,[k for k in sh[0] if k not in ('pair','fold','model')]),
            baseline={a:avg([r for r in baseline if r['model']==model and r['area']==a],[k for k in baseline[0] if k not in ('pair','fold','model','graph_index','area')]) for a in ('CIP','V3A')},
            signed25={a:float(np.mean([r['signed_sim_minus_real'] for r in curves if r['model']==model and r['area']==a and abs(r['threshold_s']-.025)<1e-12])) for a in ('CIP','V3A')})
        summary[model]['clustering']={a:{label:avg([r for r in clustering if r['model']==model and r['area']==a and (r['window_start_s']==0 if label=='post0_25' else r['window_start_s']<0)],
            ('real_mean_count','sim_mean_count','real_any_spike','sim_any_spike','real_two_plus_spikes','sim_two_plus_spikes')) for label in ('post0_25','pre_last100')} for a in ('CIP','V3A')}
    output=dict(models=summary,choices=choices,inner_candidates=inner,rows=dict(raw_outer_graphs=checked,cdf_values=len(curves)),main_cdf_metrics_max_abs_difference=maxerror)
    (ANALYSIS/'summary.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    draw(curves,baseline,population,output)
    for p,digest in hashes.items():assert fit.sha(p)==digest,p
    artifacts={p.name:fit.sha(p) for p in ANALYSIS.iterdir() if p.is_file()}
    result=dict(status='PASS',raw_outer_graphs_recomputed=checked,raw_cdf_probabilities=len(curves),first_metrics_checked=checked*5,max_abs_difference=maxerror,
        independent_raw_first_spike_and_balanced_weights=True,baseline_counts_reconstructed_from_raw_train_events=True,scope='No fitting, selection, simulation or historical multi-scale rescoring. Cached comparator verified; no real/synthetic unit matching.')
    (ANALYSIS/'raw_validation.json').write_text(json.dumps(result,indent=2)+'\n');artifacts['raw_validation.json']=fit.sha(ANALYSIS/'raw_validation.json')
    payload=dict(status='complete',script_sha256=fit.sha(__file__),input_sha256=hashes,artifact_sha256=artifacts,validation=result)
    (ANALYSIS/'manifest.json').write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(result),flush=True)


def draw(curves,baseline,population,summary):
    fig,axes=plt.subplots(2,2,figsize=(10.3,7),constrained_layout=True)
    for col,area in enumerate(('CIP','V3A')):
        for model,color,label in zip(MODELS,COLORS,('Resource control','First-spike selected')):
            take=[r for r in curves if r['model']==model and r['area']==area];times=sorted({r['threshold_s'] for r in take if r['threshold_s']<=.15+1e-12})
            values=np.array([np.mean([r['sim_cdf'] for r in take if r['threshold_s']==t]) for t in times]);signed=np.array([np.mean([r['signed_sim_minus_real'] for r in take if r['threshold_s']==t]) for t in times]);x=np.asarray(times)*1000
            axes[0,col].plot(x,values,color=color,lw=1.8,label=label);axes[1,col].plot(x,signed*100,color=color,lw=1.8,label=label)
            if model==MODELS[0]:axes[0,col].plot(x,[np.mean([r['real_cdf'] for r in take if r['threshold_s']==t]) for t in times],color='#20313d',lw=1.8,label='Recording')
        axes[0,col].set(title=area,ylabel='First post-anchor spike CDF',ylim=(0,1));axes[1,col].set(ylabel='Simulated minus recorded (pp)',xlabel='Time from recorded event (ms)');axes[1,col].axhline(0,color='#86939a',lw=.7)
        for ax in axes[:,col]:ax.axvline(25,color='#86939a',lw=.8,ls=':');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
    axes[0,0].legend(frameon=False,fontsize=8);fig.suptitle('First-spike timing distributions, including spontaneous firing\nEqual case/graph/area weights · 25 ms precedes the tested visual drives · No real/synthetic cell pairing',fontsize=11,weight='bold')
    fig.savefig(ANALYSIS/'firstlatency_cdf.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11.3,4.3),constrained_layout=True)
    for ax,key,title,ylabel in zip(axes,('mean_hz','between_unit_sd_hz','baseline_unit_rate_w1_hz'),('Mean baseline rate','Between-unit baseline rate spread','Baseline rate distributions'),('Hz/observed unit','SD across observed units (Hz)','Unit-rate distribution W1 (Hz)')):
        x=np.arange(2);width=.24
        if key!='baseline_unit_rate_w1_hz':
            actual=[summary['models'][MODELS[0]]['baseline'][a]['real_'+key] for a in ('CIP','V3A')];ax.bar(x-width,actual,width,color='#20313d',label='Recording')
        for j,(model,color,label) in enumerate(zip(MODELS,COLORS,('Control','Selected'))):
            ys=[summary['models'][model]['baseline'][a][key if key=='baseline_unit_rate_w1_hz' else 'sim_'+key] for a in ('CIP','V3A')];offset=(j-.5)*width if key=='baseline_unit_rate_w1_hz' else j*width;ax.bar(x+offset,ys,width,color=color,label=label)
        ax.set(title=title,ylabel=ylabel,xticks=x,xticklabels=['CIP','V3A']);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axes[0].legend(frameon=False,fontsize=8);fig.suptitle('Baseline heterogeneity in six-group TRAIN outputs\nRaw events in -250 to 0 ms · Unit-rate distributions without identity matching · Previously reused TRAIN data',fontsize=11,weight='bold')
    fig.savefig(ANALYSIS/'firstlatency_baseline.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(12.2,5.6),constrained_layout=True)
    for col,names in enumerate(fit.coarse.PAIRS):
        for a,area in enumerate(('CIP','V3A')):
            ax=axes[a,col]
            for model,color,label in zip(MODELS,COLORS,('Resource control','First-spike selected')):
                take=[r for r in population if r['pair']=='/'.join(names) and r['area']==area and r['model']==model];times=sorted({r['time_ms'] for r in take})
                ax.plot(times,[np.mean([r['sim_hz'] for r in take if r['time_ms']==t]) for t in times],color=color,label=label,lw=1.4)
                if model==MODELS[0]:ax.plot(times,[np.mean([r['real_hz'] for r in take if r['time_ms']==t]) for t in times],color='#20313d',label='Recording',lw=1.8)
            ax.set(title=names[a],xlim=(-100,500),ylim=(0,None));ax.axvline(0,color='#86939a',lw=.6);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
            if col==0:ax.set_ylabel(f'{area} rate (Hz/unit)')
            if a==1:ax.set_xlabel('Time from recorded event (ms)')
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=3,frameon=False,fontsize=8);fig.suptitle('Population response check alongside direct first-spike selection\nPreviously explored folds · Two output graphs per case · Full TRAIN and OUTER never reselect',fontsize=11,weight='bold')
    fig.savefig(ANALYSIS/'firstlatency_population.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()
