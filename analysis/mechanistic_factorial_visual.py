"""Four factorial variants: observed-only timing, variability and response QA."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from paired_area_followup import ROOT,PAIRS

OUT=ROOT/'results/simulation_network/mechanistic_factorial'
MODELS=('current','condition','state','both','selected')
LABELS=('Previous model','Condition tuning','Autonomous state','Both components','Inner-selected')
COLORS=('#98a5ae','#4282b8','#cb8f3f','#20846f','#7757a1')


def read(name):
    with (OUT/f'{name}.csv').open(newline='') as f:return list(csv.DictReader(f))


def main():
    rows=read('population_curves');fig,axes=plt.subplots(2,4,figsize=(12.1,5.7),constrained_layout=True)
    for col,names in enumerate(PAIRS):
        for a,area in enumerate(('CIP','V3A')):
            ax=axes[a,col]
            for model,label,color in zip(MODELS[:4],LABELS[:4],COLORS[:4]):
                take=[r for r in rows if r['pair']=='/'.join(names) and r['area']==area and r['model']==model]
                times=sorted({float(r['time_ms']) for r in take})
                real=np.array([np.mean([float(r['recorded_hz']) for r in take if float(r['time_ms'])==t]) for t in times])
                sim=np.array([np.mean([float(r['simulated_hz']) for r in take if float(r['time_ms'])==t]) for t in times])
                x=np.asarray(times).reshape(-1,2).mean(1)
                ax.plot(x,sim.reshape(-1,2).mean(1),color=color,lw=1.5,label=label)
                if model=='current':ax.plot(x,real.reshape(-1,2).mean(1),color='#20313d',lw=1.8,label='Recording',zorder=8)
            ax.set(title=names[a],xlim=(-100,500),ylim=(0,None));ax.axvline(0,color='#83909a',lw=.6)
            if col==0:ax.set_ylabel(f'{area} rate (Hz/observed unit)')
            if a==1:ax.set_xlabel('Time from recorded event (ms)')
            ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=5,frameon=False,fontsize=8)
    fig.suptitle('Known-condition drive and autonomous shared state\nFrozen parent circuit and currents · Fixed observed readout · New components selected inside TRAIN',fontsize=11,weight='bold')
    fig.savefig(OUT/'heldout_factorial_curves.png',dpi=175);plt.close(fig)
    summary={r['model']:r for r in read('summary') if r['pair']=='all'}
    detail={r['model']:r for r in read('independent_validation_summary') if r['pair']=='all'}
    metrics=([float(summary[m]['mmd']) for m in MODELS],
        [float(summary[m]['area_psth_rmse_hz']) for m in MODELS],
        [float(summary[m]['sim_cross_r']) for m in MODELS])
    fig,axes=plt.subplots(1,3,figsize=(11.6,4.4),constrained_layout=True)
    for ax,ys,title,ylabel in zip(axes,metrics,('Raw-trial joint distribution','Population response','Cross-area correlation overshoots'),
            ('Signed 5 ms RBF MMD','PSTH RMSE (Hz/unit)','Condition/group residual correlation')):
        ax.bar(np.arange(5),ys,color=COLORS,width=.62)
        lo=min(0,min(ys)*1.15);hi=max(ys)*1.18
        ax.set(title=title,ylabel=ylabel,xticks=np.arange(5),xticklabels=['Current','Condition','State','Both','Selected'],ylim=(lo,max(hi,.01)))
        for x,y in enumerate(ys):ax.text(x,y,f'{y:.3f}' if title.startswith(('Raw','Cross')) else f'{y:.2f}',ha='center',va='bottom',fontsize=8)
        if title.startswith('Cross'):
            actual=float(summary['current']['real_cross_r'])
            ax.axhline(actual,color='#20313d',ls='--',lw=1.2,label=f'Recording {actual:.3f}')
            ax.legend(frameon=False,fontsize=8,loc='upper left')
        plt.setp(ax.get_xticklabels(),rotation=30,ha='right');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Better distributional fit, but excessive cross-area synchronization\nFour fixed variants · Choice frozen inside TRAIN · Previously explored outer folds',fontsize=11,weight='bold')
    fig.savefig(OUT/'heldout_factorial_scores.png',dpi=175);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9.8,4.),constrained_layout=True)
    for ax,a,name in zip(axes,('cip','v3a'),('CIP','V3A')):
        ys=[float(summary[m][a+'_fano_sim_median']) for m in MODELS]
        actual=float(summary['current'][a+'_fano_real_median'])
        ax.bar(np.arange(5),ys,color=COLORS,width=.62)
        ax.axhline(actual,color='#20313d',ls='--',lw=1.3,label=f'Recording {actual:.2f}')
        ax.set(title=name,ylabel='Condition/group-adjusted unit Fano median',xticks=np.arange(5),xticklabels=['Current','Condition','State','Both','Selected'],ylim=(0,max(actual,max(ys))*1.22))
        for x,y in enumerate(ys):ax.text(x,y,f'{y:.2f}',ha='center',va='bottom',fontsize=9)
        plt.setp(ax.get_xticklabels(),rotation=20,ha='right');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.legend(frameon=False,fontsize=8)
    fig.suptitle('Does autonomous state recover real trial variability?\nPer-case unit medians averaged across folds/graphs · No real/synthetic cell matching',fontsize=11,weight='bold')
    fig.savefig(OUT/'heldout_factorial_variability.png',dpi=175);plt.close(fig)


if __name__=='__main__':main()
