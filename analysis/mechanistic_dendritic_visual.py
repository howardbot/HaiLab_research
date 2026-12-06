"""Portable raw 2–5 ms interval comparison for the structural dendrite test.

Geometry-matched passive and active candidates remain separate from the
effective promoted model. No new simulation, fitting or OUTER selection.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT
from mechanistic_lif_fit import sha

OUT=ROOT/'results/simulation_network/mechanistic_dendritic'
DIAG=ROOT/'results/mechanistic_dendritic_diagnostics'
MODELS=('inherited_control','geometry_matched_passive','active_candidate','effective_selected')
PHASES=('pre','early','late','post')


def matching(rates,tolerance):
    residual=np.asarray(rates,float)-np.asarray(rates,float)[0]
    return {name:dict(graph_by_area_residual_hz=residual[i].tolist(),
        mean_graphs_by_area_residual_hz=residual[i].mean(0).tolist(),
        mean_graphs_each_area_matched=bool(np.all(abs(residual[i].mean(0))<=tolerance+1e-10)),
        every_graph_each_area_matched=bool(np.all(abs(residual[i])<=tolerance+1e-10))) for i,name in enumerate(MODELS)}


def main():
    mp=OUT/'manifest.json';m=json.loads(mp.read_text());assert m['status']=='complete' and m['rows']['fits']==16
    inputs={str(mp):sha(mp),str(Path(__file__).resolve()):sha(__file__)};inputs.update(m['input_sha256'])
    outer_csv=OUT/'outer_metrics.csv';inputs[str(outer_csv)]=sha(outer_csv)
    with outer_csv.open(newline='') as stream:outer_rows=list(csv.DictReader(stream))
    outer_index={(r['pair'],int(r['fold']),r['model'],int(r['graph_index'])):r for r in outer_rows};primary_max_error=0.;primary_checked=0
    cases=[];bands={s:[] for s in ('training','outer')};density={s:[] for s in bands};probability={s:[] for s in bands};real={s:[] for s in bands}
    keys=('pair','fold','variant_names','promotion_pass','inner_statistics_json','final_training_statistics_json','rate_tolerance_hz',
        'inner_control_observed_e_pre_rates_hz','inner_arm_observed_e_pre_rates_hz',
        *[f'all_{s}_{key}' for s in ('training','outer') for key in ('band_probability','band_density','isi_probability','observed_e_pre_rates_hz')],
        'real_training_fastburst_json','real_outer_fastburst_json')
    for filename,digest in sorted(m['output_fit_sha256'].items()):
        path=OUT/filename;assert sha(path)==digest;inputs[str(path)]=digest
        with np.load(path,allow_pickle=False) as z:f={k:z[k].copy() for k in keys}
        assert tuple(map(str,f['variant_names']))==MODELS
        match={}
        for stage in bands:
            b=f[f'all_{stage}_band_probability'];d=f[f'all_{stage}_band_density'];p=f[f'all_{stage}_isi_probability'];e=f[f'all_{stage}_observed_e_pre_rates_hz']
            assert b.shape==(4,2,4,2,4) and d.shape==b.shape and p.shape==(4,2,4,2,6) and e.shape==(4,2,2)
            assert np.isfinite(b).all() and np.isfinite(d).all() and np.isfinite(p).all() and np.isfinite(e).all()
            bands[stage].append(b);density[stage].append(d);probability[stage].append(p);real[stage].append(json.loads(f[f'real_{stage}_fastburst_json'].item()))
            match[stage]=matching(e,float(f['rate_tolerance_hz']))
            if stage=='outer':
                actual=np.asarray(real[stage][-1]['band_probability'])[0,:,1]
                for mi,name in enumerate(MODELS):
                    for graph in range(2):
                        value=float(np.mean(abs(b[mi,graph,0,:,1]-actual)));row=outer_index[str(f['pair']),int(f['fold']),name,graph]
                        error=abs(value-float(row['pre_band25_mae']));assert error<1e-11;primary_max_error=max(primary_max_error,error);primary_checked+=1
        inner=np.concatenate([f['inner_control_observed_e_pre_rates_hz'][None],f['inner_arm_observed_e_pre_rates_hz']],axis=0)
        assert inner.shape==(3,2,2)
        # Effective is an eventual final-stage decision, not an INNER model.
        im=matching(np.concatenate([inner,inner[:1]],axis=0),float(f['rate_tolerance_hz']))
        match['inner']={name:im[name] for name in MODELS[:3]}
        cases.append(dict(pair=str(f['pair']),fold=int(f['fold']),promotion_pass=bool(f['promotion_pass']),matching=match,
            inner_rows=json.loads(f['inner_statistics_json'].item()),full_train_rows=json.loads(f['final_training_statistics_json'].item()),
            outer_pre_2to5_probability_by_model_graph_area=bands['outer'][-1][:,:,0,:,1].tolist(),
            outer_pre_2to5_density_by_model_graph_area=density['outer'][-1][:,:,0,:,1].tolist()))
    for path,digest in inputs.items():assert sha(path)==digest,path
    if DIAG.exists() and any(DIAG.iterdir()):raise ValueError('New empty dendritic diagnostic directory required')
    DIAG.mkdir(parents=True,exist_ok=True)
    summary=dict(status='complete',models=MODELS,promoted_cases=sum(c['promotion_pass'] for c in cases),cases=cases,stages={})
    for stage in bands:
        b=np.asarray(bands[stage]);d=np.asarray(density[stage]);p=np.asarray(probability[stage]);rb=np.asarray([r['band_probability'] for r in real[stage]]);rd=np.asarray([r['band_density'] for r in real[stage]]);rp=np.asarray([r['isi_probability'] for r in real[stage]])
        summary['stages'][stage]={}
        for k,phase in enumerate(PHASES):
            summary['stages'][stage][phase]=dict(real_2to5_probability_by_area=rb[:,k,:,1].mean(0).tolist(),real_2to5_density_by_area=rd[:,k,:,1].mean(0).tolist(),
                model_2to5_probability_by_model_area=b[:,:,:,k,:,1].mean((0,2)).tolist(),model_2to5_density_by_model_area=d[:,:,:,k,:,1].mean((0,2)).tolist(),
                real_lt2_probability_by_area=rp[:,k,:,1].mean(0).tolist(),real_lt5_probability_by_area=rp[:,k,:,2].mean(0).tolist(),real_lt10_probability_by_area=rp[:,k,:,3].mean(0).tolist(),
                model_lt2_probability_by_model_area=p[:,:,:,k,:,1].mean((0,2)).tolist(),model_lt5_probability_by_model_area=p[:,:,:,k,:,2].mean((0,2)).tolist(),model_lt10_probability_by_model_area=p[:,:,:,k,:,3].mean((0,2)).tolist(),
                real_5to10_probability_by_area=rb[:,k,:,2].mean(0).tolist(),model_5to10_probability_by_model_area=b[:,:,:,k,:,2].mean((0,2)).tolist())
        summary['stages'][stage]['pre']['primary_2to5_mae_by_model']=np.mean(abs(b[:,:,:,0,:,1]-rb[:,None,None,0,:,1]),axis=(0,2,3)).tolist()
    summary['matching_counts']={s:{name:{key:sum(c['matching'][s][name][key] for c in cases) for key in ('mean_graphs_each_area_matched','every_graph_each_area_matched')} for name in (MODELS[:3] if s=='inner' else MODELS)} for s in ('inner','training','outer')}
    collateral=('first_early_mae','first_legacy_mae','first_cond25_mae','first_full_mae','first_no_spike_mae','mmd','area_psth_rmse_hz',
        'peak_amplitude_error','peak_time_error_ms','postpeak_error','covariance_error','real_cross_r','sim_cross_r','fano_distribution_w1','isi_cdf_mae')
    summary['outer_collateral_by_model']={name:{key:float(np.mean([float(r[key]) for r in outer_rows if r['model']==name])) for key in collateral} for name in MODELS}
    summary['interpretation']='Equal case/graph/area weights. Fraction pools same-unit/trial raw intervals within each area; density is absolute short intervals per observed-unit second. Matching constrains mean over two graphs separately by area; every-graph matching is disclosed separately. Passive/active compare identical geometry, not independent evidence of unique brain structure. Reused folds do not justify independent-fold confidence intervals.'
    (DIAG/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    target=summary['stages']['outer']['pre'];fig,axes=plt.subplots(1,2,figsize=(11.1,4.4),constrained_layout=True);x=np.arange(2);width=.19
    for ax,key,title,ylabel,scale in ((axes[0],'probability','PRE 2–5 ms interval fraction','2–5 ms intervals / all intervals (%)',100),
        (axes[1],'density','PRE absolute 2–5 ms interval density','2–5 ms intervals per observed unit per second',1)):
        r=np.asarray(target[f'real_2to5_{key}_by_area']);v=np.asarray(target[f'model_2to5_{key}_by_model_area'])
        for offset,values,color,label in ((-1.5,r,'#20313d','Recording'),(-.5,v[0],'#9aa6ae','Inherited'),(.5,v[1],'#4386b2','Same-geometry passive'),(1.5,v[3],'#19856f','Effective final')):
            ax.bar(x+offset*width,values*scale,width,color=color,label=label)
        ax.scatter(x+1.5*width,v[2]*scale,s=70,marker='D',facecolors='none',edgecolors='#b04749',linewidths=1.5,label='Active candidate (includes rejected)',zorder=6)
        ax.set(title=title,ylabel=ylabel,xticks=x,xticklabels=['CIP','V3A'],ylim=(0,None));ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False,fontsize=8)
    fig.suptitle(f'Geometry-matched passive and active dendrite test: {summary["promoted_cases"]}/16 cases promoted\nHeldout observed-unit intervals, both events in -250 to 0 ms · Diagnostic candidates remain distinct from effective models',fontsize=10.5,weight='bold')
    fig.savefig(DIAG/'dendritic_gap.png',dpi=180);plt.close(fig)
    validation=dict(status='PASS',fits=16,array_shapes_finiteness_and_provenance_pass=True,passive_active_effective_distinct=True,matching_mean_and_graph_separate=True,
        primary_graph_scores_checked=primary_checked,primary_array_vs_csv_max_difference=primary_max_error,
        scope='Reads frozen arrays whose raw metric/physics verification is performed by the independent case audit. No simulation or selection; no fabricated independent-fold uncertainty.')
    artifacts={p.name:sha(p) for p in DIAG.iterdir() if p.is_file()}
    (DIAG/'manifest.json').write_text(json.dumps(dict(status='complete',script_sha256=sha(__file__),source_sha256={str(Path(__file__).resolve()):sha(__file__)},input_sha256=inputs,artifact_sha256=artifacts,validation=validation),indent=2)+'\n')
    print(json.dumps(dict(promoted_cases=summary['promoted_cases'],outer_pre=target,matching_counts=summary['matching_counts'])),flush=True)


if __name__=='__main__':main()
