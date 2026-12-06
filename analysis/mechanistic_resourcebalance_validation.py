"""Observed-only response, covariance and variability of frozen resource-balance outputs.

Two new variants are compared with two explicitly cached factorial controls.
Errors and correlation deviations are computed per graph before averaging.
"""
import json
from pathlib import Path

import numpy as np

import mechanistic_resourcebalance_timing_report as report
from mechanistic_lif_validation import area_curve, population_residuals, covariance, sha, LAGS
from mechanistic_recruitment_validation import summarize
from mechanistic_factorial_validation import first_peak
from two_area_spiking import write_table

ROOT=report.lif.ROOT
OUT=report.FIT_DIR
PARENT=ROOT/'results/simulation_network/mechanistic_weakstate'
FACTORIAL=ROOT/'results/simulation_network/mechanistic_factorial'


def response_shape(real_curve,graph_curves):
    """Independent fixed-window shape diagnostics, before graph averaging."""
    actual=real_curve.reshape(75,2,2).mean(1)
    simulated=graph_curves.reshape(2,75,2,2).mean(2)
    base=actual[:25].mean(0);sbase=simulated[:,:25].mean(1)
    peak=actual[28:35].max(0);speak=simulated[:,28:35].max(1)
    height=np.mean(abs(speak-peak)/np.maximum(abs(peak-base),5.),axis=1)
    rt=35.+10.*first_peak(actual[28:35],axis=0)
    st=35.+10.*first_peak(simulated[:,28:35],axis=1)
    result=dict(shape_peak_height_normalized_mae=float(height.mean()),shape_peak_time_mae_ms=float(np.mean(abs(st-rt))))
    for a,label in enumerate(('cip','v3a')):
        result.update({f'{label}_early30_100_real_hz':float(actual[28:35,a].mean()),
            f'{label}_early30_100_sim_hz':float(simulated[:,28:35,a].mean()),
            f'{label}_early30_100_abs_error_hz':float(np.mean(abs(simulated[:,28:35,a].mean(1)-actual[28:35,a].mean()))),
            f'{label}_post100_200_real_minus_baseline_hz':float(actual[35:45,a].mean()-base[a]),
            f'{label}_post100_200_sim_minus_baseline_hz':float(np.mean(simulated[:,35:45,a].mean(1)-sbase[:,a])),
            f'{label}_rebound150_250_real_minus_baseline_hz':float(actual[40:50,a].mean()-base[a]),
            f'{label}_rebound150_250_sim_minus_baseline_hz':float(np.mean(simulated[:,40:50,a].mean(1)-sbase[:,a]))})
    errors=[]
    for name,start,end in (('post100_150',35,40),('post150_200',40,45),('post200_500',45,75)):
        r=actual[start:end].mean(0)-base;s=simulated[:,start:end].mean(1)-sbase
        errors.append((s-r)/np.maximum(abs(r),5.))
        for a,label in enumerate(('cip','v3a')):
            result.update({f'{label}_{name}_real_minus_baseline_hz':float(r[a]),
                f'{label}_{name}_sim_minus_baseline_hz':float(s[:,a].mean()),
                f'{label}_{name}_abs_error_hz':float(np.mean(abs(s[:,a]-r[a])))})
    result['shape_postcontrast_normalized_rmse']=float(np.sqrt(np.mean(np.stack(errors,axis=1)**2,axis=(1,2))).mean())
    return result


def covariance_diagnostics(real,draws,area,rc,rg,rw,sc,sg,sw):
    rr,rd=population_residuals(real,rc,rg,rw,area);actual=covariance(rr,rd)
    scale=np.sqrt(np.maximum(np.diag(actual),.05));denom=scale[:,None]*scale[None,:]
    def corr(c):
        return float(c[0,1]/np.sqrt(c[0,0]*c[1,1])) if c[0,0]>0 and c[1,1]>0 else np.nan
    generated=[];errors=[];rvalues=[];rerror=[]
    for draw in draws:
        sr,sd=population_residuals(draw,sc,sg,sw,area);value=covariance(sr,sd)
        generated.append(value);errors.append(np.linalg.norm((value-actual)/denom));rvalues.append(corr(value));rerror.append(abs(corr(value)-corr(actual)))
    return dict(covariance_error=float(np.mean(errors)),real_cross_r=corr(actual),sim_cross_r=float(np.mean(rvalues)),cross_r_abs_error=float(np.mean(rerror)),
        cross_covariance_real=float(actual[0,1]),cross_covariance_sim=float(np.mean(generated,axis=0)[0,1]),
        graph0_covariance_error=float(errors[0]),graph1_covariance_error=float(errors[1]),
        graph0_cross_r=float(rvalues[0]),graph1_cross_r=float(rvalues[1]),
        graph0_cross_r_abs_error=float(rerror[0]),graph1_cross_r_abs_error=float(rerror[1]))


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());assert manifest['status']=='complete' and manifest['rows']['fits']==16
    parent_manifest=json.loads((PARENT/'manifest.json').read_text());factorial_manifest=json.loads((FACTORIAL/'manifest.json').read_text());metrics_rows=[];curves=[];lags=[];hashes={}
    model_names=report.MODELS
    for names in report.fit.coarse.PAIRS:
        for fold in range(4):
            filename=f'{"_".join(names)}_fold{fold}_fit.npz';path=OUT/filename;parent=PARENT/filename
            assert sha(path)==manifest['output_fit_sha256'][filename] and sha(parent)==parent_manifest['output_fit_sha256'][filename]
            hashes[str(path)]=sha(path);hashes[str(parent)]=sha(parent)
            grandparent=FACTORIAL/filename;assert sha(grandparent)==factorial_manifest['output_fit_sha256'][filename];hashes[str(grandparent)]=sha(grandparent)
            with np.load(path,allow_pickle=False) as f,np.load(parent,allow_pickle=False) as old,np.load(grandparent,allow_pickle=False) as original:
                pair=str(f['pair']);area=f['area'];weights=f['sim_weights'];real=f['real_counts5ms']
                for key in ('area','real_counts5ms','real_conditions','real_groups','real_weights','sim_conditions','sim_groups','sim_weights','train_rows','test_rows'):
                    np.testing.assert_array_equal(f[key],old[key])
                np.testing.assert_array_equal(f['all_sim_counts5ms'][0],old['all_sim_counts5ms'][1])
                draws_by_model={'historical_current':original['all_sim_counts5ms'][0], 'historical_condition':old['all_sim_counts5ms'][0],
                    'weak_control':f['all_sim_counts5ms'][0], 'resource_selected':f['all_sim_counts5ms'][1]}
                real_curve=area_curve(real,area,f['real_weights'])
                residual,dof=population_residuals(real,f['real_conditions'],f['real_groups'],f['real_weights'],area)
                actual10=real.reshape(len(real),75,2,len(area)).sum(2)
                realstats=report.fit.dispersion(actual10,f['real_conditions'],f['real_groups'],f['real_weights'],area)
                for model in model_names:
                    draws=draws_by_model[model]
                    metrics,gcurves,scurve,slag,rlag=summarize(real_curve,draws,area,weights,residual,dof,f['sim_conditions'],f['sim_groups'])
                    metrics.update(response_shape(real_curve,gcurves))
                    metrics.update(covariance_diagnostics(real,draws,area,f['real_conditions'],f['real_groups'],f['real_weights'],f['sim_conditions'],f['sim_groups'],weights))
                    simstats=[report.fit.dispersion(draw.reshape(len(draw),75,2,len(area)).sum(2),f['sim_conditions'],f['sim_groups'],weights,area) for draw in draws]
                    metrics['fano_distribution_w1']=float(np.mean([report.fit.fano_distance(realstats,s,area) for s in simstats]))
                    for a,label in enumerate(('cip','v3a')):
                        metrics[label+'_fano_real_median']=float(np.nanmedian(realstats['fano'][area==a]))
                        metrics[label+'_fano_sim_median']=float(np.mean([np.nanmedian(s['fano'][area==a]) for s in simstats]))
                        real10=real_curve[:,a].reshape(75,2).mean(1);graph10=gcurves[:,:,a].reshape(2,75,2).mean(2)
                        metrics.update({label+'_real_baseline_hz':float(real_curve[:50,a].mean()),
                            label+'_sim_baseline_hz':float(gcurves[:,:50,a].mean()),
                            label+'_baseline_abs_error_hz':float(np.mean(abs(gcurves[:,:50,a].mean(1)-real_curve[:50,a].mean())))})
                        for name,start,end,offset in (('peak',30,40,55.),('wide_peak',28,35,35.)):
                            r=real10[start:end];s=graph10[:,start:end];rt=offset+10.*int(first_peak(r));st=offset+10.*first_peak(s,axis=1)
                            metrics.update({f'{label}_{name}_real_hz':float(r.max()),f'{label}_{name}_sim_hz':float(s.max(1).mean()),
                                f'{label}_{name}_abs_error_hz':float(np.mean(abs(s.max(1)-r.max()))),
                                f'{label}_{name}_real_time_ms':float(rt),f'{label}_{name}_sim_time_ms':float(st.mean()),
                                f'{label}_{name}_time_abs_error_ms':float(np.mean(abs(st-rt)))})
                    metrics_rows.append(dict(pair=pair,fold=fold,model=model,**metrics))
                    for t in range(150):
                        for a,label in enumerate(('CIP','V3A')):
                            curves.append(dict(pair=pair,fold=fold,model=model,area=label,time_ms=-250+(t+.5)*5,
                                recorded_hz=float(real_curve[t,a]),simulated_hz=float(scurve[t,a]),graph0_hz=float(gcurves[0,t,a]),graph1_hz=float(gcurves[1,t,a])))
                    for j,lag in enumerate(LAGS):lags.append(dict(pair=pair,fold=fold,model=model,lag_ms=int(lag*5),recorded=float(rlag[j]),simulated=float(slag[j])))
    for name,rows in (('population_curves',curves),('residual_lag',lags),('independent_validation',metrics_rows)):write_table(OUT/f'{name}.csv',rows)
    keys=[key for key in metrics_rows[0] if key not in ('pair','fold','model')];summary=[]
    for pair in [*sorted({r['pair'] for r in metrics_rows}),'all']:
        for model in model_names:
            take=[r for r in metrics_rows if r['model']==model and (pair=='all' or r['pair']==pair)]
            summary.append(dict(pair=pair,model=model,**{key:float(np.mean([r[key] for r in take])) for key in keys}))
    write_table(OUT/'independent_validation_summary.csv',summary)
    dependencies=[Path(__file__),Path(report.__file__),Path(__file__).with_name('mechanistic_lif_validation.py'),Path(__file__).with_name('mechanistic_recruitment_validation.py'),
        Path(__file__).with_name('mechanistic_adaptation_validation.py'),Path(__file__).with_name('mechanistic_factorial_validation.py'),Path(__file__).with_name('simulation_statistics.py'),OUT/'manifest.json',PARENT/'manifest.json',FACTORIAL/'manifest.json']
    hashes.update({str(p):sha(p) for p in dependencies})
    payload=dict(status='complete',script_sha256=sha(__file__),input_sha256=hashes,output_csv_sha256={f'{name}.csv':sha(OUT/f'{name}.csv') for name in ('population_curves','residual_lag','independent_validation','independent_validation_summary')},
        rows=dict(cases=16,models=4,metrics=len(metrics_rows)),
        scope='Frozen-output diagnostics only. Two new variants, historical current and condition from frozen factorial/weakstate fits. Weak-control fine counts exactly replay frozen weak-selected output. No fitting or selection.',
        scoring='10ms POST 0-500ms PSTH RMSE per graph then mean. Residual covariance from trial POST total observed population counts adjusted condition/group; mean graph-wise normalized Frobenius error and mean absolute graph correlation error. Floor 0.05 only in covariance-error normalization, not r. Fano is condition/group residual unit-count dispersion; distribution comparison, no cell matching. Peak windows 50-150ms and30-100ms, earliest maximum within1e-10Hz, bin-center timing is not spike error in ms.',
        limitations='TRAIN response peak height/time, signed postpeak contrasts, covariance/r and rate/Fano enter strict selection guards. OUTER folds were explored previously; inherited gamma and parent use TRAIN data. Neither inner guard nor matching summary metrics establishes unique brain structure.')
    (OUT/'validation_manifest.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status='complete',metrics=len(metrics_rows))),flush=True)


if __name__=='__main__':main()
