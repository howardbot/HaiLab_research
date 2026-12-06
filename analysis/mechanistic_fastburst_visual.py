"""Brief scientific comparison of fast ISIs and rate-matching diagnostics.

Uses frozen final fit arrays and provenance. It never promotes a diagnostic
candidate, fits a threshold or calls the simulator. Failed candidates remain
explicit open markers beside the actual effective final model.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT
from mechanistic_lif_fit import sha

OUT=ROOT/'results/simulation_network/mechanistic_fastburst'
DIAG=ROOT/'results/mechanistic_fastburst_diagnostics'
MODELS=('inherited_control','fast_candidate','effective_selected')


def main():
    mp=OUT/'manifest.json';manifest=json.loads(mp.read_text());assert manifest['status']=='complete' and manifest['rows']['fits']==16
    inputs={str(mp):sha(mp)};inputs.update(manifest['input_sha256']);inputs[str(Path(__file__).resolve())]=sha(__file__)
    probability=[];density=[];actual_probability=[];actual_density=[];cases=[];stage_probability={k:[] for k in ('training','outer')};stage_bands={k:[] for k in ('training','outer')};stage_real={k:[] for k in ('training','outer')}
    fields=('pair','fold','variant_names','promotion_pass','selected_dose_pa','selected_dc_offsets_pa','selection_source','inner_eligible','train_eligible',
        'inherited_feedback_jump_pa','all_outer_isi_probability','all_outer_isi_density','all_outer_band_probability','all_outer_band_density',
        'real_outer_fastburst_json','real_training_fastburst_json','inner_statistics_json','final_training_statistics_json','rate_tolerance_hz',
        'all_training_isi_probability','all_training_band_probability',
        'inner_selected_graph_e_pre_rate_residual_hz','training_selected_graph_e_pre_rate_residual_hz','outer_selected_graph_e_pre_rate_residual_hz')
    for filename,digest in sorted(manifest['output_fit_sha256'].items()):
        path=OUT/filename;assert sha(path)==digest;inputs[str(path)]=digest
        with np.load(path,allow_pickle=False) as saved:f={k:saved[k].copy() for k in fields}
        assert tuple(map(str,f['variant_names']))==MODELS
        # [model, graph, phase, area, threshold], PRE=0 and <10ms=3.
        assert f['all_outer_isi_probability'].shape==(3,2,4,2,6)
        probability.append(f['all_outer_isi_probability'][:,:,0,:,3]);density.append(f['all_outer_isi_density'][:,:,0,:,3])
        actual=json.loads(f['real_outer_fastburst_json'].item());actual_probability.append(np.asarray(actual['isi_probability'])[0,:,3]);actual_density.append(np.asarray(actual['isi_density'])[0,:,3])
        for stage in ('training','outer'):
            phase_probability=f['all_'+stage+'_isi_probability'];phase_bands=f['all_'+stage+'_band_probability']
            assert phase_probability.shape==(3,2,4,2,6) and phase_bands.shape==(3,2,4,2,4)
            stage_probability[stage].append(phase_probability);stage_bands[stage].append(phase_bands)
            stage_real[stage].append(json.loads(f['real_'+stage+'_fastburst_json'].item()))
        matching={}
        for scope,field in (('inner','inner_selected_graph_e_pre_rate_residual_hz'),('full_train','training_selected_graph_e_pre_rate_residual_hz'),('outer','outer_selected_graph_e_pre_rate_residual_hz')):
            residual=np.asarray(f[field],float);assert residual.shape==(2,2);mean=residual.mean(0);tolerance=float(f['rate_tolerance_hz'])
            matching[scope]=dict(graph_by_area_residual_hz=residual.tolist(),mean_graphs_by_area_residual_hz=mean.tolist(),
                mean_graphs_each_area_within_1hz=bool(np.all(abs(mean)<=tolerance+1e-10)),each_graph_each_area_within_1hz=bool(np.all(abs(residual)<=tolerance+1e-10)))
        cases.append(dict(pair=str(f['pair']),fold=int(f['fold']),inherited_feedback_jump_pa=float(f['inherited_feedback_jump_pa']),
            candidate_feedback_jump_pa=float(f['selected_dose_pa']),candidate_dc_offsets_pa=f['selected_dc_offsets_pa'].tolist(),
            promotion_pass=bool(f['promotion_pass']),inner_eligible=bool(f['inner_eligible']),full_train_eligible=bool(f['train_eligible']),
            selection_source=str(f['selection_source']),matching=matching,
            outer_probability_by_model_graph_area=probability[-1].tolist(),outer_density_by_model_graph_area=density[-1].tolist(),
            inner_rows=json.loads(f['inner_statistics_json'].item()),full_train_rows=json.loads(f['final_training_statistics_json'].item())))
    for path,digest in inputs.items():assert sha(path)==digest,path
    if DIAG.exists() and any(DIAG.iterdir()):raise ValueError('New empty fastburst diagnostic directory required')
    DIAG.mkdir(parents=True,exist_ok=True)
    pr=np.asarray(probability);de=np.asarray(density);rp=np.asarray(actual_probability);rd=np.asarray(actual_density)
    assert np.isfinite(pr).all() and np.isfinite(de).all() and np.isfinite(rp).all() and np.isfinite(rd).all()
    result=dict(status='complete',models=MODELS,real_probability_by_area=rp.mean(0).tolist(),real_density_by_area=rd.mean(0).tolist(),
        probability_by_model_area=pr.mean((0,2)).tolist(),density_by_model_area=de.mean((0,2)).tolist(),
        primary_mae_by_model=np.mean(abs(pr-rp[:,None,None,:]),axis=(0,2,3)).tolist(),
        density_mae_by_model=np.mean(abs(de-rd[:,None,None,:]),axis=(0,2,3)).tolist(),promoted_cases=sum(c['promotion_pass'] for c in cases),
        matching_counts={scope:{level:sum(c['matching'][scope][level] for c in cases) for level in ('mean_graphs_each_area_within_1hz','each_graph_each_area_within_1hz')} for scope in ('inner','full_train','outer')},
        cases=cases,scope='All sixteen pair-fold cases, equal graph and area weight; graph-wise errors before averaging. Dependencies preclude independent-fold confidence intervals. Rate-matching rule concerns two-graph average observed synthetic E rates per area; graph-wise residuals are disclosed separately. Failed diagnostic candidates are never effective selected models.')
    result['stage_interval_diagnostics']={}
    for stage in ('training','outer'):
        values=np.asarray(stage_probability[stage]);bands=np.asarray(stage_bands[stage]);real_values=np.asarray([r['isi_probability'] for r in stage_real[stage]]);real_bands=np.asarray([r['band_probability'] for r in stage_real[stage]])
        result['stage_interval_diagnostics'][stage]={}
        for phase,name in enumerate(('pre','early','late','post')):
            # Values are probabilities, never percentages; area order is CIP,V3A.
            result['stage_interval_diagnostics'][stage][name]=dict(
                real_lt2_by_area=real_values[:,phase,:,1].mean(0).tolist(),real_lt5_by_area=real_values[:,phase,:,2].mean(0).tolist(),
                real_lt10_by_area=real_values[:,phase,:,3].mean(0).tolist(),real_2to5_by_area=real_bands[:,phase,:,1].mean(0).tolist(),
                real_5to10_by_area=real_bands[:,phase,:,2].mean(0).tolist(),
                model_lt2_by_model_area=values[:,:,:,phase,:,1].mean((0,2)).tolist(),model_lt5_by_model_area=values[:,:,:,phase,:,2].mean((0,2)).tolist(),
                model_lt10_by_model_area=values[:,:,:,phase,:,3].mean((0,2)).tolist(),model_2to5_by_model_area=bands[:,:,:,phase,:,1].mean((0,2)).tolist(),
                model_5to10_by_model_area=bands[:,:,:,phase,:,2].mean((0,2)).tolist())
    (DIAG/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.2),constrained_layout=True);x=np.arange(2);width=.22
    for ax,real,values,title,ylabel,scale in ((axes[0],rp.mean(0),pr.mean((0,2)),'PRE fast-interval fraction','Intervals <10 ms / all intervals (%)',100),
        (axes[1],rd.mean(0),de.mean((0,2)),'PRE absolute fast-interval density','Intervals <10 ms per observed unit per second',1)):
        ax.bar(x-width,real*scale,width,color='#20313d',label='Recording')
        ax.bar(x,values[0]*scale,width,color='#b18445',label='Inherited model')
        ax.bar(x+width,values[2]*scale,width,color='#19856f',label='Effective final model')
        ax.scatter(x+width,values[1]*scale,s=70,marker='D',facecolors='none',edgecolors='#b04749',linewidths=1.5,zorder=6,label='Tested candidate (includes rejected)')
        ax.set(title=title,ylabel=ylabel,xticks=x,xticklabels=['CIP','V3A'],ylim=(0,None));ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False,fontsize=8)
    fig.suptitle(f'Fast feedback with TRAIN rate compensation: {result["promoted_cases"]}/16 cases promoted\nHeldout raw same-unit/trial intervals, both events in -250 to 0 ms · Candidate and effective model kept separate',fontsize=10.5,weight='bold')
    fig.savefig(DIAG/'fastburst_gap.png',dpi=180);plt.close(fig)
    validation=dict(status='PASS',fits=16,scientific_array_shapes_and_finiteness=True,all_provenance_inputs_unchanged=True,
        rate_matching_mean_and_graph_residuals_separate=True,diagnostic_candidate_not_promoted_by_plot=True,
        scope='Visualization reads arrays independently validated by the main raw physics/metric audit; it does not rerun the simulator or treat dependent folds as independent replicates.')
    artifacts={p.name:sha(p) for p in DIAG.iterdir() if p.is_file()}
    (DIAG/'manifest.json').write_text(json.dumps(dict(status='complete',script_sha256=sha(__file__),source_sha256={str(Path(__file__).resolve()):sha(__file__)},input_sha256=inputs,artifact_sha256=artifacts,validation=validation),indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('promoted_cases','real_probability_by_area','probability_by_model_area','real_density_by_area','density_by_model_area','matching_counts')}),flush=True)


if __name__=='__main__':main()
