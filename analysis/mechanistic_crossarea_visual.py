"""Fixed-readout visual comparisons of the cross-area mechanism experiment."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch
import numpy as np

from paired_area_followup import ROOT,PAIRS
import mechanistic_crossarea_experiment as experiment
import mechanistic_crossarea_timing as timing

OUT=ROOT/'results/simulation_network/mechanistic_crossarea'
COLORS={'historical_regional':'#7f9ab0','local':'#aeb5bb','selected':'#137e70'}
LABELS={'historical_regional':'Previous regional model','local':'Matched local control','selected':'TRAIN-selected topology'}


def read(name):
    with (OUT/f'{name}.csv').open(newline='') as stream:return list(csv.DictReader(stream))


def main():
    topology()
    exact_timing()
    rows=read('population_curves')
    fig,axes=plt.subplots(2,4,figsize=(12.1,5.7),constrained_layout=True)
    for col,names in enumerate(PAIRS):
        for a,area in enumerate(('CIP','V3A')):
            ax=axes[a,col]
            for model in ('historical_regional','local','selected'):
                take=[row for row in rows if row['pair']=='/'.join(names) and row['area']==area and row['model']==model]
                times=sorted({float(row['time_ms']) for row in take})
                real=np.array([np.mean([float(row['recorded_hz']) for row in take if float(row['time_ms'])==t]) for t in times])
                sim=np.array([np.mean([float(row['simulated_hz']) for row in take if float(row['time_ms'])==t]) for t in times])
                x=np.asarray(times).reshape(-1,2).mean(1)
                ax.plot(x,sim.reshape(-1,2).mean(1),color=COLORS[model],lw=1.6,label=LABELS[model],ls='--' if model=='historical_regional' else '-')
                if model=='local':ax.plot(x,real.reshape(-1,2).mean(1),color='#20313d',lw=1.9,label='Recording',zorder=8)
            ax.axvline(0,color='#7d8b95',lw=.6);ax.set(title=names[a],xlim=(-100,500),ylim=(0,None))
            if col==0:ax.set_ylabel(f'{area} rate (Hz / observed unit)')
            if a==1:ax.set_xlabel('Time from recorded event (ms)')
            ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.14)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=8,frameon=False)
    fig.suptitle('Direct population projection, hidden relay, or shared input?\nObserved readouts fixed · Topology selected with TRAIN raw timing only · Previously explored outer folds',fontsize=11,weight='bold')
    fig.savefig(OUT/'heldout_crossarea_curves.png',dpi=175);plt.close(fig)
    summary={row['model']:row for row in read('independent_validation_summary') if row['pair']=='all'}
    models=('historical_regional','local','selected')
    values=([float(summary[m]['area_psth_rmse_hz']) for m in models],
            [np.mean([float(summary[m][f'{a}_wide_peak_time_abs_error_ms']) for a in ('cip','v3a')]) for m in models])
    fig,axes=plt.subplots(1,2,figsize=(9.3,4.2),constrained_layout=True)
    for ax,ys,title,ylabel in zip(axes,values,('Whole response','Population peak timing'),('PSTH RMSE (Hz/unit)','Mean absolute peak-bin error (ms)')):
        ax.bar(np.arange(3),ys,color=[COLORS[m] for m in models],width=.58)
        for x,y in enumerate(ys):ax.text(x,y,f'{y:.2f}',ha='center',va='bottom',fontsize=9)
        ax.set(title=title,ylabel=ylabel,xticks=np.arange(3),xticklabels=['Previous\nregional','Matched\nlocal','TRAIN-selected\ntopology'],ylim=(0,max(max(ys)*1.22,.2)))
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Matched control and historical best are both retained\nPeak-bin width 10 ms · These are not individual-spike timing errors',fontsize=11,weight='bold')
    fig.savefig(OUT/'heldout_crossarea_errors.png',dpi=175);plt.close(fig)
    rasters()


def exact_timing():
    directory=ROOT/'results/mechanistic_crossarea_timing'
    with (directory/'summary.csv').open(newline='') as stream:
        rows=[row for row in csv.DictReader(stream) if row['area']=='joint_direct_sum' and np.isclose(float(row['tau_s']),.005)]
    with (directory/'joint_rbf_summary.csv').open(newline='') as stream:joint=list(csv.DictReader(stream))
    families=('local','shared','direct_ff','direct_fb','direct_bidir','relay_ff','relay_fb','relay_bidir')
    models=tuple('family_'+family for family in families)+('selected',)
    labels=('Local control','Shared input','Direct V3A to CIP','Direct CIP to V3A','Direct bidirectional',
        'Relay V3A to CIP','Relay CIP to V3A','Relay bidirectional','TRAIN-selected topology')
    def score(data,model,key):return np.mean([float(row[key]) for row in data if row['model']==model and row.get(key) not in ('',None)])
    fig,axes=plt.subplots(1,2,figsize=(10.5,5.6),constrained_layout=True)
    for ax,data,key,title in ((axes[0],rows,'signed_mean_discrepancy','Raw timing: 5 ms kernel'),
                              (axes[1],joint,'joint_rbf_u','Joint two-area response: RBF')):
        values=[score(data,model,key) for model in models]
        ax.barh(np.arange(9),values,color=['#9caab2']*8+['#137e70'],height=.65)
        historical=score(data,'historical_regional',key)
        ax.axvline(historical,color='#557c9d',ls='--',lw=1.4,label='Previous regional model')
        ax.axvline(0,color='#6d7c85',lw=.5)
        ax.set(title=title,yticks=np.arange(9),yticklabels=labels,xlabel='Signed U statistic (lower is better)')
        ax.invert_yaxis();ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.14);ax.set_axisbelow(True)
        ax.tick_params(axis='y',labelsize=8)
        ax.legend(fontsize=8,loc='lower right',frameon=False)
    fig.suptitle('Held-out raw-spike timing and joint-response comparison\nStrength/topology chosen only in TRAIN · Fixed observed readouts · Scores are not millisecond errors',fontsize=11,weight='bold')
    fig.savefig(OUT/'heldout_crossarea_timing.png',dpi=175);plt.close(fig)


def topology():
    """Schematic model paths; positions do not imply anatomical coordinates."""
    fig,axes=plt.subplots(1,4,figsize=(12.2,3.5),constrained_layout=True)
    for ax,kind,title in zip(axes,('local','shared','direct','relay'),
            ('Local control','Shared hidden input','Population projection','Hidden relay')):
        ax.set(xlim=(0,1),ylim=(0,1),title=title);ax.axis('off')
        def node(x,y,label,color):
            ax.add_patch(FancyBboxPatch((x-.145,y-.065),.29,.13,boxstyle='round,pad=.015',facecolor=color,edgecolor='#536772',lw=.8))
            ax.text(x,y,label,ha='center',va='center',fontsize=8)
        def arrow(a,b,color='#647985',style='-'):
            ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=11,color=color,lw=1.4,linestyle=style))
        node(.2,.2,'V3A readout','#e0e8ed');node(.8,.2,'CIP readout','#e0e8ed')
        if kind!='shared':
            node(.2,.47,'Hidden V3A\nprojection E/I','#d8eae5');arrow((.2,.28),(.2,.39))
        if kind in ('local','direct'):
            node(.8,.47,'Hidden CIP\nprojection E/I','#d8eae5');arrow((.8,.28),(.8,.39))
        if kind=='shared':
            node(.5,.82,'Hidden common\nE/I pool','#e9e0f0')
            arrow((.42,.75),(.24,.28),'#8a699f');arrow((.58,.75),(.76,.28),'#8a699f')
        elif kind=='direct':
            arrow((.35,.44),(.68,.25),'#137e70')
        elif kind=='relay':
            node(.5,.82,'Hidden relay\nE/I pool','#f2e5d2')
            arrow((.27,.55),(.42,.75),'#ae7c35');arrow((.59,.75),(.77,.28),'#ae7c35')
        ax.text(.5,.02,'No recorded-to-recorded cross edge',ha='center',fontsize=7.5,color='#425866')
    fig.suptitle('Alternative model routes, not identified anatomical neuron pairs\nRelevant pools shown · Reverse/bidirectional versions also tested · All arms retain the same 20 hidden cells',fontsize=10.5,weight='bold')
    OUT.mkdir(parents=True,exist_ok=True);fig.savefig(OUT/'crossarea_topologies.png',dpi=175);plt.close(fig)


def rasters():
    """Show predeclared conditions, fold0 and graph0, without trial matching."""
    fig,axes=plt.subplots(2,4,figsize=(12.1,5.8),constrained_layout=True)
    conditions=(0,24,48,72)
    for col,names in enumerate(PAIRS):
        path=OUT/f'{"_".join(names)}_fold0_fit.npz'
        with np.load(path) as saved:
            p=experiment.lif.Parameters(**json.loads(saved['parameters_json'].item()))
            index=int(saved['selected_candidate_index']);archive_path=str(saved['archive_paths'][index])
            raw=timing.real_population_events(names);test=np.isin(raw['source_rows'],saved['test_rows'])
            rr=[];ss=[]
            for condition in conditions:
                for group in sorted(set(raw['group'][test])):
                    chosen=np.flatnonzero(test&(raw['condition']==condition)&(raw['group']==group));assert len(chosen)>=1;rr.append(int(chosen[0]))
                for group in sorted(set(saved['sim_groups'])):
                    chosen=np.flatnonzero((saved['sim_conditions']==condition)&(saved['sim_groups']==group));assert len(chosen)==1;ss.append(int(chosen[0]))
            with np.load(archive_path) as archive:
                result=experiment.restore_result(archive,p,'outer_graph0_')
                observed=np.arange(int(saved['n_observed']))
                sim=timing.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],192,
                    archive['outer_graph0_network_area'],observed,tuple(np.bincount(saved['area'],minlength=2)))
            for a in (0,1):
                ax=axes[a,col]
                for row,(real_i,sim_i) in enumerate(zip(rr,ss)):
                    ax.vlines(1000*raw['measures'][real_i][a].times_s,row-.34,row+.34,color='#20313d',lw=.45)
                    ax.vlines(1000*sim[sim_i][a].times_s,row+10-.34,row+10+.34,color='#137e70',lw=.45)
                ax.axhline(8.5,color='#bdc4c9',lw=.6);ax.axvline(0,color='#7d8b95',lw=.6)
                ax.set(title=names[a],xlim=(0,200),ylim=(18,-1),yticks=[3.5,13.5],yticklabels=['Real','Simulated'])
                if a==1:ax.set_xlabel('Time from recorded event (ms)')
                ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Raw observed-population spike rasters: fixed fold0 / graph0 / four conditions\n8 real and 8 simulated trials per panel · No trial/cell identity pairing · Hidden events excluded',fontsize=10.5,weight='bold')
    fig.savefig(OUT/'heldout_crossarea_rasters.png',dpi=175);plt.close(fig)


if __name__=='__main__':main()
