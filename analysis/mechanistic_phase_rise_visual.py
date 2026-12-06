"""Display all finite-rise hypotheses and training selection against recordings."""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT, PAIRS

OUT=ROOT/'results/simulation_network/mechanistic_lif_phase_rise'
MODELS=('previous_rise','step','rise5','advance5_rise5','advance10_rise10','selected')
LABELS=('Previous\nselection','Step\ncontrol','Rise\n5 ms','Earlier 5 ms\n+ rise 5 ms','Earlier 10 ms\n+ rise 10 ms','New TRAIN\nselection')
COLORS=('#a5adb3','#c0c6ca','#c19244','#5e99b6','#9279b5','#17816f')


def read(name):
    with (OUT/f'{name}.csv').open(newline='') as stream:return list(csv.DictReader(stream))


def main():
    rows,selection=read('population_curves'),read('selection')
    failed=sum(r['no_eligible_candidate']=='True' for r in selection)
    fig,axes=plt.subplots(2,4,figsize=(12.2,5.8),constrained_layout=True)
    for col,names in enumerate(PAIRS):
        for a,area in enumerate(('CIP','V3A')):
            ax=axes[a,col]
            for model,label,color in zip(('previous_rise','step','selected'),('Previous TRAIN selection','Original step control','New TRAIN selection'),(COLORS[0],COLORS[1],COLORS[-1])):
                take=[r for r in rows if r['pair']=='/'.join(names) and r['area']==area and r['model']==model]
                times=sorted({float(r['time_ms']) for r in take})
                actual=np.array([np.mean([float(r['recorded_hz']) for r in take if float(r['time_ms'])==t]) for t in times])
                sim=np.array([np.mean([float(r['simulated_hz']) for r in take if float(r['time_ms'])==t]) for t in times])
                time=np.array(times).reshape(-1,2).mean(1)
                ax.plot(time,sim.reshape(-1,2).mean(1),color=color,lw=1.8 if model=='selected' else 1.2,label=label)
                if model=='previous_rise':ax.plot(time,actual.reshape(-1,2).mean(1),color='#21323f',lw=2.,label='Recording',zorder=6)
            ax.axvline(0,color='#869098',lw=.6)
            ax.set(title=names[a],xlim=(-100,500),ylim=(0,None))
            if col==0:ax.set_ylabel(f'{area} rate (Hz/unit)')
            if a==1:ax.set_xlabel('Time from recorded stimulus event (ms)')
            ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=8,frameon=False)
    fig.suptitle('Autonomous networks: paired input arrival and causal rise\n'+f'Four pairs · Two new paired timings · Noise and network fixed · {failed}/16 selections flagged',fontsize=12,weight='bold')
    fig.savefig(OUT/'heldout_phase_rise_brief.png',dpi=175);plt.close(fig)

    summary={r['model']:r for r in read('independent_validation_summary') if r['pair']=='all'}
    values=([float(summary[m]['area_psth_rmse_hz']) for m in MODELS],
            [np.mean([float(summary[m][f'{area}_wide_peak_time_abs_error_ms']) for area in ('cip','v3a')]) for m in MODELS])
    fig,axes=plt.subplots(1,2,figsize=(10.7,4.2),constrained_layout=True)
    for ax,ys,title,ylabel in zip(axes,values,('A  Full response curve','B  Peak timing in the 30–100 ms window'),('PSTH RMSE (Hz/unit)','Mean absolute bin-center error (ms)')):
        ax.bar(np.arange(len(MODELS)),ys,color=COLORS,width=.65)
        ax.set(title=title,ylabel=ylabel,xticks=np.arange(len(MODELS)),xticklabels=LABELS,ylim=(0,max(max(ys)*1.18,.2)))
        for i,y in enumerate(ys):ax.text(i,y,f'{y:.2f}',ha='center',va='bottom',fontsize=9)
        ax.spines[['top','right']].set_visible(False);ax.tick_params(axis='x',labelsize=8);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('All fixed input-rise hypotheses retained\nFine TRAIN PSTH / peak guard used for selection · Previously explored outer folds · 10 ms peak resolution',fontsize=11,weight='bold')
    fig.savefig(OUT/'heldout_phase_rise_errors.png',dpi=175);plt.close(fig)


if __name__=='__main__':main()
