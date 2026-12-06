"""Descriptive attribution audit along exported order, not absolute clock time.

No causal test, new significance search, or change to previous primary models.
Raw 220x groups are treated as observed export groups; physical sessions unknown.
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/hailab-matplotlib')
import json
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paired_area_followup import ROOT,PAIRS,load,rates,design,residual,corr
from tuning_shared_variability import table

OUT=ROOT/'results'/'slow_component_diagnostics'


def raw_groups(s):
    out=[]
    for t in s['trials']:
        ids=np.asarray(t.EID).ravel()
        codes=ids[(ids>=2200)&(ids<2300)]
        assert len(codes)==1
        out.append(int(codes[0]))
    return np.array(out)


def explained_by(c,y,extra):
    """Nested in-sample SSE reduction, descriptive and nonnegative."""
    r=residual(c,y);rr=residual(np.column_stack([c,extra]),y)
    total=(r*r).sum(0)
    return 1-(rr*rr).sum(0)/total


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    unitrows,grouprows,summaries,proxyrows,placeholderrows,hashes=[],[],[],[],[],{}
    for pi,(an,bn) in enumerate(PAIRS):
        a,b=load(an),load(bn);pair=an+'/'+bn
        assert np.array_equal(a['cond'],b['cond'])
        g=raw_groups(a);assert np.array_equal(g,raw_groups(b))
        codes=np.unique(g);onehot=(g[:,None]==codes).astype(float)
        c=design(a['cond'],np.arange(len(g)))
        full=design(a['cond'],np.arange(len(g)),True)
        drift=full[:,96:]
        ncond=len(np.unique(a['cond'],axis=0))
        complete=[code for code in codes if len(np.unique(a['cond'][g==code],axis=0))==ncond]
        assert len(complete)>=4
        early=np.isin(g,complete[:2]);late=np.isin(g,complete[-2:])
        fig,axes=plt.subplots(3,2,figsize=(12,10),constrained_layout=True,gridspec_kw={'height_ratios':[1,1,.65]})
        collected={}
        for ai,s in enumerate([a,b]):
            hashes[s['name']]=s['sha256'];collected[s['name']]={}
            yrates=[rates(s,118,-.2,0),rates(s,118,0,.5)]
            dr2=[];gr2=[];delta=[]
            for wi,(window,y) in enumerate(zip(['baseline','stimulus'],yrates)):
                assert np.all(np.isfinite(y))
                r=residual(c,y)
                sd=r.std(0);assert np.all(sd>0)
                dr2.append(explained_by(c,y,drift));gr2.append(explained_by(c,y,onehot))
                delta.append(r[late].mean(0)-r[early].mean(0))
                mean=np.array([r[g==code].mean(0) for code in codes])
                collected[s['name']][window]=dict(residual=r,means=mean)
                ax=axes[ai,wi]
                heat=ax.imshow((mean/sd).T,aspect='auto',cmap='RdBu_r',vmin=-1.5,vmax=1.5)
                ax.set_yticks(np.arange(len(s['labels'])),s['labels'],fontsize=8)
                ax.set_xticks(np.arange(len(codes)),[str(x) for x in codes])
                ax.set_title(f"{s['name']} {window}: condition-adjusted / residual SD")
                ax.set_xlabel('Raw 220x group (last group incomplete)')
                for k,code in enumerate(codes):
                    for j,label in enumerate(s['labels']):
                        grouprows.append(dict(pair=pair,session=s['name'],unit=label,window=window,raw_group=int(code),
                                              n_trials=int((g==code).sum()),complete=code in complete,
                                              condition_adjusted_Hz=float(mean[k,j]),standardized=float(mean[k,j]/sd[j])))
            evoked=yrates[1]-yrates[0]
            evoked_drift=explained_by(c,evoked,drift)
            evoked_group=explained_by(c,evoked,onehot)
            for j,label in enumerate(s['labels']):
                unitrows.append(dict(pair=pair,session=s['name'],unit=label,
                                     baseline_group_R2=float(gr2[0][j]),stimulus_group_R2=float(gr2[1][j]),
                                     baseline_drift_R2=float(dr2[0][j]),stimulus_drift_R2=float(dr2[1][j]),
                                     baseline_late_minus_early_Hz=float(delta[0][j]),stimulus_late_minus_early_Hz=float(delta[1][j]),
                                     evoked_drift_R2=float(evoked_drift[j]),evoked_group_R2=float(evoked_group[j]),
                                     evoked_late_minus_early_Hz=float(delta[1][j]-delta[0][j]),
                                     same_change_sign=bool(delta[0][j]*delta[1][j]>0)))
            row=dict(pair=pair,session=s['name'],n_units=len(s['labels']),complete_groups=len(complete),
                     median_baseline_group_R2=float(np.median(gr2[0])),median_stimulus_group_R2=float(np.median(gr2[1])),
                     median_baseline_drift_R2=float(np.median(dr2[0])),median_stimulus_drift_R2=float(np.median(dr2[1])),
                     median_evoked_group_R2=float(np.median(evoked_group)),median_evoked_drift_R2=float(np.median(evoked_drift)),
                     mean_baseline_late_minus_early_Hz=float(delta[0].mean()),mean_stimulus_late_minus_early_Hz=float(delta[1].mean()),
                     mean_evoked_late_minus_early_Hz=float((delta[1]-delta[0]).mean()),
                     same_change_sign_units=int(np.sum(delta[0]*delta[1]>0)),
                     across_unit_baseline_stimulus_change_r=corr(delta[0],delta[1]),
                     top_unit_fraction_of_standardized_stimulus_drift_R2=float(np.max(dr2[1])/np.sum(dr2[1])))
            summaries.append(row);print(json.dumps(row),flush=True)
            affected=np.array([any(len(tr[j])==1 and tr[j][0]<0 for tr in s['spikes']) for j in range(len(s['labels']))])
            keep=~affected
            assert np.any(keep)
            placeholderrows.append(dict(pair=pair,session=s['name'],all_units=len(keep),retained_units=int(keep.sum()),
                                        omitted_units=';'.join(label for label,flag in zip(s['labels'],affected) if flag),
                                        all_baseline_change_Hz=float(delta[0].mean()),all_stimulus_change_Hz=float(delta[1].mean()),
                                        retained_baseline_change_Hz=float(delta[0][keep].mean()),retained_stimulus_change_Hz=float(delta[1][keep].mean()),
                                        retained_evoked_change_Hz=float((delta[1][keep]-delta[0][keep]).mean())))
        proxy=np.column_stack([np.isfinite(a['ev'][140]).astype(float),a['ev'][190]-a['ev'][120]])
        proxy_res=residual(c,proxy)
        for ai,s in enumerate([a,b]):
            ax=axes[2,ai]
            for window in ['baseline','stimulus']:
                means=collected[s['name']][window]['means'].mean(1)
                valid=np.isin(codes,complete)
                line=ax.plot(codes[valid],means[valid],marker='o',label=window)[0]
                ax.plot(codes[~valid],means[~valid],marker='o',mfc='none',ls='none',color=line.get_color())
                for j,proxy_name in enumerate(['reward140_presence','event190_minus120']):
                    pp=np.array([proxy_res[g==code,j].mean() for code in complete])
                    yy=np.array([means[np.where(codes==code)[0][0]] for code in complete])
                    proxyrows.append(dict(pair=pair,session=s['name'],window=window,proxy=proxy_name,
                                          n_complete_groups=len(complete),descriptive_group_correlation=corr(yy,pp)))
            ax.axhline(0,color='gray',lw=.8);ax.set(title=s['name']+' population mean',ylabel='Condition-adjusted Hz',xlabel='Raw 220x group')
            ax.legend(fontsize=8)
        fig.suptitle(pair+' | Export-order audit; no absolute session clock',fontsize=13)
        fig.colorbar(heat,ax=axes[:2,:].ravel().tolist(),shrink=.65,label='Condition-adjusted group mean / unit residual SD',extend='both')
        fig.savefig(OUT/(an+'_'+bn+'.png'),dpi=170);fig.savefig(OUT/(an+'_'+bn+'.pdf'));plt.close(fig)
    table(OUT/'unit_summary.csv',unitrows);table(OUT/'group_unit_rates.csv',grouprows)
    table(OUT/'area_summary.csv',summaries);table(OUT/'proxy_descriptive.csv',proxyrows)
    table(OUT/'placeholder_sensitivity.csv',placeholderrows)
    (OUT/'manifest.json').write_text(json.dumps(dict(date='2026-09-29',source_sha256=hashes,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),windows={'baseline':[-.2,0],'stimulus':[0,.5]},
        controls='96 exported conditions',groups='raw EID in [2200,2300), exactly one/trial',
        contrast='last two complete 220x groups minus first two complete groups; partial final group retained in fit/plots but not contrast',
        metrics='In-sample nested SSE reductions, descriptive group means and unit changes; no p values',
        limitations=['event times are trial relative; absolute chronology not established','R2 can reflect fitted noise',
                     'group averages and across-unit correlations are descriptive, not independent-replicate inference',
                     'baseline and stimulus rates do not distinguish physiology from recording instability',
                     'reward event is not verified correctness; 190-120 is not verified decision RT']),indent=2)+'\n')


if __name__=='__main__':main()
