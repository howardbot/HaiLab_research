"""Summarize frozen weak-state diagnostics and draw compact scientific figures."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import mechanistic_weakstate_timing_report as report

OUT=report.FIT_DIR
TIMING=report.OUT
MODELS=report.MODELS
LABELS=('Earlier current','Condition only','Weak state selected','Previous strong selection')
SHORT=('Current','Condition','Weak selected','Previous selected')
COLORS=('#8c9aa5','#347caf','#19856f','#c58a43')


def read(path):
    with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))


def mean(rows,key):return float(np.mean([float(r[key]) for r in rows]))
def truth(value):return str(value).lower()=='true'


def main():
    summary=read(TIMING/'summary.csv');first=read(TIMING/'first_spike_summary.csv')
    detail=read(OUT/'independent_validation.csv');curves=read(OUT/'population_curves.csv');selection=read(OUT/'selection.csv')
    table={r['model']:r for r in read(OUT/'independent_validation_summary.csv') if r['pair']=='all'}
    kernel={m:{str(tau):{key:mean([r for r in summary if r['model']==m and float(r['tau_s'])==tau],key) for key in ('rr','ss','rs','kernel_score','mmd')} for tau in report.TAUS_S} for m in MODELS}
    firstmeans={m:{key:mean([r for r in first if r['model']==m],key) for key in ('first_spike_cdf_mae','no_spike_abs_error','unit_mean_count_w1')} for m in MODELS}
    numeric={m:{k:float(v) for k,v in table[m].items() if k not in ('pair','model')} for m in MODELS}
    comparisons=[]
    for pair in sorted({r['pair'] for r in detail}):
        for fold in range(4):
            cases={r['model']:r for r in detail if r['pair']==pair and int(r['fold'])==fold}
            k={m:mean([r for r in summary if r['pair']==pair and int(r['fold'])==fold and r['model']==m and float(r['tau_s'])==.005],'mmd') for m in MODELS}
            comparisons.append(dict(pair=pair,fold=fold,delta_mmd_weak_minus_condition=k['weak_selected']-k['condition'],
                delta_covariance_weak_minus_condition=float(cases['weak_selected']['covariance_error'])-float(cases['condition']['covariance_error']),
                delta_cross_r_error_weak_minus_condition=float(cases['weak_selected']['cross_r_abs_error'])-float(cases['condition']['cross_r_abs_error'])))
    selected_counts={str(f):sum(float(r['state_fraction'])==f for r in selection) for f in (0.,.025,.05,.1,.2)}
    payload=dict(kernel_by_tau=kernel,first_spike=firstmeans,validation=numeric,selected_fraction_counts=selected_counts,
        selected_common_fraction_counts={str(c):sum(float(r['state_cross_fraction'])==c for r in selection) for c in (0.,.25)},
        inner_fallback_cases=sum(truth(r['no_eligible_candidate']) for r in selection),
        final_absolute_rate_closed=sum(truth(r['final_selected_absolute_rate_closed']) for r in selection),
        final_relative_eligible=sum(truth(r['final_selected_relative_eligible']) for r in selection),
        per_case_weak_minus_condition=comparisons,
        weak_vs_condition=dict(mmd_improved_cases=sum(r['delta_mmd_weak_minus_condition'] < -1e-12 for r in comparisons),
            covariance_worsened_cases=sum(r['delta_covariance_weak_minus_condition']>1e-10 for r in comparisons),
            cross_r_error_worsened_cases=sum(r['delta_cross_r_error_weak_minus_condition']>1e-10 for r in comparisons)))
    (OUT/'diagnostic_summary.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    fig,axes=plt.subplots(1,4,figsize=(13.4,4.3),constrained_layout=True)
    values=([kernel[m]['0.005']['mmd'] for m in MODELS],[numeric[m]['area_psth_rmse_hz'] for m in MODELS],
        [numeric[m]['covariance_error'] for m in MODELS],[numeric[m]['cross_r_abs_error'] for m in MODELS])
    for ax,ys,title,ylabel in zip(axes,values,('Raw spike timing distribution','Population response','Population count covariance','Cross-area correlation error'),
            ('Signed 5 ms RBF MMD','10 ms PSTH RMSE (Hz/unit)','Normalized Frobenius error','Mean graph-wise |r - recording|')):
        ax.bar(np.arange(4),ys,color=COLORS,width=.65);ax.set(title=title,ylabel=ylabel,xticks=np.arange(4),xticklabels=SHORT)
        lo=min(0,min(ys)*1.15);hi=max(.01,max(ys)*1.22);ax.set_ylim(lo,hi)
        for x,y in enumerate(ys):ax.text(x,y,f'{y:.3f}' if max(ys)<2 else f'{y:.2f}',ha='center',va='bottom',fontsize=8)
        plt.setp(ax.get_xticklabels(),rotation=28,ha='right');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Weak autonomous shared state with TRAIN dependency guards\n16 previously explored pair-fold cases · Two output graphs per case · Fixed choices before OUTER',fontsize=11,weight='bold')
    fig.savefig(OUT/'heldout_weakstate_scores.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(12.2,5.7),constrained_layout=True)
    for col,names in enumerate(report.fit.coarse.PAIRS):
        for a,area in enumerate(('CIP','V3A')):
            ax=axes[a,col]
            for model,label,color in zip(MODELS,LABELS,COLORS):
                take=[r for r in curves if r['pair']=='/'.join(names) and r['area']==area and r['model']==model];times=sorted({float(r['time_ms']) for r in take})
                x=np.asarray(times).reshape(-1,2).mean(1)
                sim=np.array([mean([r for r in take if float(r['time_ms'])==t],'simulated_hz') for t in times]);ax.plot(x,sim.reshape(-1,2).mean(1),color=color,lw=1.4,label=label)
                if model==MODELS[0]:
                    real=np.array([mean([r for r in take if float(r['time_ms'])==t],'recorded_hz') for t in times]);ax.plot(x,real.reshape(-1,2).mean(1),color='#20313d',lw=1.8,label='Recording',zorder=8)
            ax.set(title=names[a],xlim=(-100,500),ylim=(0,None));ax.axvline(0,color='#83909a',lw=.6)
            if col==0:ax.set_ylabel(f'{area} rate (Hz/observed unit)')
            if a==1:ax.set_xlabel('Time from recorded event (ms)')
            ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=5,frameon=False,fontsize=7.8)
    fig.suptitle('Observed population responses across the four paired recordings\nAverage of previously explored folds and generated graphs · No real/synthetic neuron matching',fontsize=11,weight='bold')
    fig.savefig(OUT/'heldout_weakstate_curves.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11.6,4.2),constrained_layout=True)
    for ax,key,title in zip(axes[:2],('delta_covariance_weak_minus_condition','delta_cross_r_error_weak_minus_condition'),('Covariance trade-off','Correlation trade-off')):
        for pair,color in zip(sorted({r['pair'] for r in comparisons}),('#347caf','#19856f','#c58a43','#885da8')):
            take=[r for r in comparisons if r['pair']==pair];ax.scatter([r['delta_mmd_weak_minus_condition'] for r in take],[r[key] for r in take],s=32,color=color,label=pair)
        ax.axhline(0,color='#88939a',lw=.8);ax.axvline(0,color='#88939a',lw=.8);ax.set(title=title,xlabel='Delta MMD: weak minus condition',ylabel='Delta covariance error' if 'covariance' in key else 'Delta |r - recording|')
        ax.spines[['top','right']].set_visible(False)
    ys=[firstmeans[m]['first_spike_cdf_mae'] for m in MODELS];ax=axes[2];ax.bar(np.arange(4),ys,color=COLORS,width=.65)
    for i,y in enumerate(ys):ax.text(i,y,f'{y:.4f}',ha='center',va='bottom',fontsize=8)
    ax.set(title='First post-event spike distribution',ylabel='Mean fixed-threshold CDF error',xticks=np.arange(4),xticklabels=SHORT,ylim=(0,max(ys)*1.2))
    plt.setp(ax.get_xticklabels(),rotation=28,ha='right');ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=7);fig.suptitle('Guarding TRAIN does not guarantee OUTER improvement\nEach scatter point averages two graphs of one pair-fold · CDF includes no-spike trials at infinity',fontsize=11,weight='bold')
    fig.savefig(OUT/'heldout_weakstate_tradeoffs.png',dpi=170);plt.close(fig)
    sources=[Path(__file__),Path(report.__file__)];inputs=[TIMING/'manifest.json',TIMING/'summary.csv',TIMING/'first_spike_summary.csv',OUT/'validation_manifest.json',OUT/'independent_validation.csv',OUT/'independent_validation_summary.csv',OUT/'population_curves.csv',OUT/'selection.csv']
    artifacts=[OUT/'diagnostic_summary.json',*sorted(OUT.glob('heldout_weakstate_*.png'))]
    (OUT/'visual_manifest.json').write_text(json.dumps(dict(status='complete',input_sha256={str(p):report.fit.sha(p) for p in [*sources,*inputs]},artifact_sha256={str(p):report.fit.sha(p) for p in artifacts}),indent=2)+'\n')
    print(json.dumps(dict(status='complete',diagnostic_summary=str(OUT/'diagnostic_summary.json'))),flush=True)


if __name__=='__main__':main()
