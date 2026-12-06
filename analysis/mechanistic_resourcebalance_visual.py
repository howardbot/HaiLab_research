"""Compact frozen-output resource-balance diagnostics and scientific figures."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import mechanistic_resourcebalance_timing_report as report

OUT=report.FIT_DIR
TIMING=report.OUT
MODELS=report.MODELS
LABELS=('Earlier current','Condition only','Weak-state control','Resource selected')
SHORT=('Current','Condition','Weak control','Resource selected')
COLORS=('#9ba8b0','#4383b0','#c58a43','#19856f')


def read(path):
    with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))


def mean(rows,key):return float(np.mean([float(r[key]) for r in rows]))


def main():
    summary=read(TIMING/'summary.csv');first=read(TIMING/'first_spike_summary.csv');detail=read(OUT/'independent_validation.csv')
    curves=read(OUT/'population_curves.csv');table={r['model']:r for r in read(OUT/'independent_validation_summary.csv') if r['pair']=='all'}
    kernel={m:{str(tau):{key:mean([r for r in summary if r['model']==m and float(r['tau_s'])==tau],key) for key in ('rr','ss','rs','kernel_score','mmd')} for tau in report.TAUS_S} for m in MODELS}
    firstmeans={m:{key:mean([r for r in first if r['model']==m],key) for key in ('first_spike_cdf_mae','no_spike_abs_error','unit_mean_count_w1')} for m in MODELS}
    numeric={m:{k:float(v) for k,v in table[m].items() if k not in ('pair','model')} for m in MODELS}
    inner=[];choices=[];inputs=[]
    for path in sorted(OUT.glob('*_fit.npz')):
        with np.load(path,allow_pickle=False) as f:
            case=dict(pair=str(f['pair']),fold=int(f['fold']));rows=json.loads(f['inner_statistics_json'].item())
            for index,row in enumerate(rows):inner.append(dict(case,candidate_index=index,**row))
            choices.append(dict(case,candidate_index=int(f['selected_candidate_index']),exc_u=float(f['exc_u'][1]),
                area_gains=f['resource_area_gains'][1].tolist(),common_gain=float(f['resource_common_gain'][1]),
                fallback=bool(f['no_eligible_candidate']),final_eligible=bool(f['final_train_relative_eligible'][1]),
                final_absolute_rate_closed=bool(f['final_train_absolute_rate_closure_pass'][1])))
        inputs.append(path)
    guardkeys=sorted({k for row in inner for k,v in row.items() if k.endswith('_guard_pass') and isinstance(v,bool)})
    def counts(rows):
        return dict(candidates=len(rows),eligible=sum(bool(r['eligible']) for r in rows),
            rejection_counts={key:sum(not bool(r[key]) for r in rows) for key in guardkeys},
            invalid_fano=sum(not bool(r.get('fano_valid',False)) for r in rows),
            nonfinite_kernel=sum(not bool(r.get('kernel_score_finite',False)) for r in rows))
    grouped={str(u):counts([r for r in inner if float(r['exc_u'])==u]) for u in (4.,6.,8.,12.)}
    delta=[]
    for pair in sorted({r['pair'] for r in detail}):
        for fold in range(4):
            cases={r['model']:r for r in detail if r['pair']==pair and int(r['fold'])==fold}
            ks={m:mean([r for r in summary if r['pair']==pair and int(r['fold'])==fold and r['model']==m and float(r['tau_s'])==.005],'mmd') for m in MODELS}
            delta.append(dict(pair=pair,fold=fold,mmd=ks['resource_selected']-ks['weak_control'],
                height=float(cases['resource_selected']['shape_peak_height_normalized_mae'])-float(cases['weak_control']['shape_peak_height_normalized_mae']),
                timing=float(cases['resource_selected']['shape_peak_time_mae_ms'])-float(cases['weak_control']['shape_peak_time_mae_ms']),
                post=float(cases['resource_selected']['shape_postcontrast_normalized_rmse'])-float(cases['weak_control']['shape_postcontrast_normalized_rmse'])))
    payload=dict(kernel_by_tau=kernel,first_spike=firstmeans,validation=numeric,choices=choices,
        selected_u_counts={str(u):sum(r['exc_u']==u for r in choices) for u in (4.,6.,8.,12.)},
        inner_guards_by_u=grouped,guard_counts_overlap=True,final_relative_eligible=sum(r['final_eligible'] for r in choices),
        final_absolute_rate_closed=sum(r['final_absolute_rate_closed'] for r in choices),fallback_cases=sum(r['fallback'] for r in choices),per_case_delta=delta)
    (OUT/'diagnostic_summary.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    fig,axes=plt.subplots(1,4,figsize=(13.5,4.3),constrained_layout=True)
    values=([kernel[m]['0.005']['mmd'] for m in MODELS],[numeric[m]['shape_peak_height_normalized_mae'] for m in MODELS],
        [numeric[m]['shape_peak_time_mae_ms'] for m in MODELS],[numeric[m]['shape_postcontrast_normalized_rmse'] for m in MODELS])
    for ax,ys,title,ylabel in zip(axes,values,('Raw spike timing distribution','Early peak height','Early population peak timing','Signed postpeak contrasts'),
            ('Signed 5 ms RBF MMD','Normalized peak height MAE','Peak time MAE (10 ms bins; ms)','Normalized six-component RMSE')):
        ax.bar(np.arange(4),ys,color=COLORS,width=.65);ax.set(title=title,ylabel=ylabel,xticks=np.arange(4),xticklabels=SHORT)
        ax.set_ylim(min(0,min(ys)*1.15),max(.01,max(ys)*1.22))
        for x,y in enumerate(ys):ax.text(x,y,f'{y:.4f}' if max(ys)<.1 else f'{y:.3f}',ha='center',va='bottom',fontsize=8)
        plt.setp(ax.get_xticklabels(),rotation=28,ha='right');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    active=sum(r['exc_u']!=4. for r in choices)
    fig.suptitle(f'Charge-balanced input resource test: {active}/16 cases select a changed resource\nAll choices frozen inside TRAIN · Four matched global-u candidates · Previously explored OUTER folds',fontsize=11,weight='bold')
    fig.savefig(OUT/'heldout_resourcebalance_scores.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(12.2,5.7),constrained_layout=True)
    for col,names in enumerate(report.fit.coarse.PAIRS):
        for a,area in enumerate(('CIP','V3A')):
            ax=axes[a,col]
            for model,label,color in zip(MODELS,LABELS,COLORS):
                take=[r for r in curves if r['pair']=='/'.join(names) and r['area']==area and r['model']==model];times=sorted({float(r['time_ms']) for r in take});x=np.asarray(times).reshape(-1,2).mean(1)
                sim=np.array([mean([r for r in take if float(r['time_ms'])==t],'simulated_hz') for t in times]);ax.plot(x,sim.reshape(-1,2).mean(1),color=color,lw=1.4,label=label)
                if model==MODELS[0]:
                    actual=np.array([mean([r for r in take if float(r['time_ms'])==t],'recorded_hz') for t in times]);ax.plot(x,actual.reshape(-1,2).mean(1),color='#20313d',lw=1.8,label='Recording',zorder=8)
            ax.set(title=names[a],xlim=(-100,500),ylim=(0,None));ax.axvline(0,color='#83909a',lw=.6)
            if col==0:ax.set_ylabel(f'{area} rate (Hz/observed unit)')
            if a==1:ax.set_xlabel('Time from recorded event (ms)')
            ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=5,frameon=False,fontsize=7.8)
    fig.suptitle('Observed population responses across four paired recordings\nMean of previously explored folds and generated graphs · Population curves do not pair individual real and synthetic spikes',fontsize=11,weight='bold')
    fig.savefig(OUT/'heldout_resourcebalance_curves.png',dpi=170);plt.close(fig)
    plotkeys=guardkeys;labels=[k.replace('_guard_pass','').replace('_','\n') for k in plotkeys]
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.6),constrained_layout=True)
    matrix=np.array([[grouped[str(u)]['rejection_counts'][k] for k in plotkeys] for u in (4.,6.,8.,12.)])
    im=axes[0].imshow(matrix,aspect='auto',vmin=0,vmax=16,cmap='Blues');axes[0].set(yticks=np.arange(4),yticklabels=['u4 control','u6','u8','u12'],xticks=np.arange(len(labels)),xticklabels=labels,title='TRAIN guard failures (counts can overlap)')
    plt.setp(axes[0].get_xticklabels(),fontsize=7)
    for i in range(4):
        for j in range(len(labels)):axes[0].text(j,i,str(matrix[i,j]),ha='center',va='center',fontsize=8,color='white' if matrix[i,j]>8 else '#20313d')
    fig.colorbar(im,ax=axes[0],label='Cases failing guard / 16',shrink=.8)
    for u,color in zip((4.,6.,8.,12.),COLORS):
        take=[r for r in inner if float(r['exc_u'])==u];values=[float(r['kernel_score']) for r in take];axes[1].scatter(np.repeat(u,len(values)),values,s=22,color=color,alpha=.8)
    axes[1].set(xticks=[4,6,8,12],xlabel='Global E resource u',ylabel='INNER raw-trial kernel forecast score',title='All INNER candidates, including ineligible')
    axes[1].spines[['top','right']].set_visible(False);axes[1].grid(axis='y',alpha=.15)
    fig.suptitle('Why candidates are retained or rejected\nFour candidates ×16 cases · Scores cannot override failed shape, rate, variability or dependency guards',fontsize=11,weight='bold')
    fig.savefig(OUT/'resourcebalance_inner_guards.png',dpi=170);plt.close(fig)
    sources=[Path(__file__),Path(report.__file__)];inputs.extend([TIMING/'manifest.json',TIMING/'summary.csv',TIMING/'first_spike_summary.csv',OUT/'validation_manifest.json',OUT/'independent_validation.csv',OUT/'independent_validation_summary.csv',OUT/'population_curves.csv'])
    artifacts=[OUT/'diagnostic_summary.json',*sorted(OUT.glob('*resourcebalance_*.png'))]
    (OUT/'visual_manifest.json').write_text(json.dumps(dict(status='complete',input_sha256={str(p):report.fit.sha(p) for p in [*sources,*inputs]},artifact_sha256={str(p):report.fit.sha(p) for p in artifacts}),indent=2)+'\n')
    print(json.dumps(dict(status='complete',selected_u_counts=payload['selected_u_counts'])),flush=True)


if __name__=='__main__':main()
