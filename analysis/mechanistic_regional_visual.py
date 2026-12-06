"""Compare physically simulated regional input profiles with global control."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from paired_area_followup import ROOT,PAIRS

OUT=ROOT/'results/simulation_network/mechanistic_lif_regional'


def read(name):
    with (OUT/f'{name}.csv').open(newline='') as f:return list(csv.DictReader(f))


def main():
    rows=read('population_curves')
    fig,axes=plt.subplots(2,4,figsize=(12.2,5.8),constrained_layout=True)
    for col,names in enumerate(PAIRS):
        for ai,area in enumerate(('CIP','V3A')):
            ax=axes[ai,col]
            for model,label,color in (('global_control','Previous common input','#a5adb3'),('regional','Regional input profiles','#17816f')):
                take=[r for r in rows if r['pair']=='/'.join(names) and r['area']==area and r['model']==model]
                times=sorted({float(r['time_ms']) for r in take})
                real=np.array([np.mean([float(r['recorded_hz']) for r in take if float(r['time_ms'])==t]) for t in times])
                sim=np.array([np.mean([float(r['simulated_hz']) for r in take if float(r['time_ms'])==t]) for t in times])
                time=np.array(times).reshape(-1,2).mean(1)
                ax.plot(time,sim.reshape(-1,2).mean(1),color=color,lw=1.8,label=label)
                if model=='global_control':ax.plot(time,real.reshape(-1,2).mean(1),color='#21323f',lw=2.,label='Recording',zorder=6)
            ax.set(title=names[ai],xlim=(-100,500),ylim=(0,None));ax.axvline(0,color='#869098',lw=.6)
            if col==0:ax.set_ylabel(f'{area} rate (Hz/unit)')
            if ai==1:ax.set_xlabel('Time from recorded event (ms)')
            ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=8,frameon=False)
    fig.suptitle('Autonomous network with area-specific causal input profiles\nTRAIN-only area choices · No new amplitude fitting · All recorded readouts retained',fontsize=12,weight='bold')
    fig.savefig(OUT/'heldout_regional_brief.png',dpi=175);plt.close(fig)
    summary={r['model']:r for r in read('independent_validation_summary') if r['pair']=='all'}
    models=('global_control','regional');colors=('#a5adb3','#17816f')
    values=([float(summary[m]['area_psth_rmse_hz']) for m in models],
            [np.mean([float(summary[m][f'{a}_wide_peak_time_abs_error_ms']) for a in ('cip','v3a')]) for m in models])
    fig,axes=plt.subplots(1,2,figsize=(8.8,4.),constrained_layout=True)
    for ax,ys,title,ylabel in zip(axes,values,('Full response curve','Peak timing, 30–100 ms'),('PSTH RMSE (Hz/unit)','Mean absolute bin-center error (ms)')):
        ax.bar([0,1],ys,color=colors,width=.55);ax.set(title=title,ylabel=ylabel,xticks=[0,1],xticklabels=['Previous common input','Regional profiles'],ylim=(0,max(max(ys)*1.18,.2)))
        for i,y in enumerate(ys):ax.text(i,y,f'{y:.2f}',ha='center',va='bottom')
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Larger input hypothesis class: 5 global sources → 25 regional combinations\nPreviously explored outer folds · Peak-bin resolution 10 ms',fontsize=11,weight='bold')
    fig.savefig(OUT/'heldout_regional_errors.png',dpi=175);plt.close(fig)


if __name__=='__main__':main()
