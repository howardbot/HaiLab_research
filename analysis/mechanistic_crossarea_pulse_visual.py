"""Plot all predeclared route families' model-only pulse recovery."""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT
from mechanistic_lif_crossarea import FAMILIES

OUT=ROOT/'results/mechanistic_crossarea_pulses'
LABELS=('Local control','Shared hidden input','Direct V3A to CIP','Direct CIP to V3A','Direct bidirectional',
        'Relay V3A to CIP','Relay CIP to V3A','Relay bidirectional')
COLORS=('#798991','#9772a6','#4577ac','#c17b45','#ac4e64','#39896f','#a5a13b','#2b9caa')


def main():
    with (OUT/'area_incremental_response.csv').open(newline='') as stream:rows=list(csv.DictReader(stream))
    fig,axes=plt.subplots(1,2,figsize=(10.,4.6),constrained_layout=True)
    for ax,area in zip(axes,('CIP','V3A')):
        for family,label,color in zip(FAMILIES,LABELS,COLORS):
            values=[]
            for gap in (.05,.15,.3):
                take=[row for row in rows if row['area']==area and row['family']==family and np.isclose(float(row['gap_s']),gap)]
                assert len(take)==8
                first=np.mean([float(row['first_evoked_mean_count']) for row in take]);second=np.mean([float(row['second_increment_mean_count']) for row in take])
                values.append(second/first if first>0 else np.nan)
            ax.plot([50,150,300],values,color=color,label=label,ls='--' if family.startswith('relay') else '-',marker='o',ms=3,lw=1.35)
        ax.axhline(1,color='#7d8990',lw=.6)
        ax.set(title=area,xlabel='Gap between 100 ms pulses (ms)',xticks=[50,150,300]);ax.margins(y=.15)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('Second incremental response / first effect')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=8,frameon=False)
    fig.suptitle('Recovery predictions overlap across alternative network routes\nFour pairs / fold0 / fixed TRAIN strength · All fit failures retained · No matching real pulse data',fontsize=10.5,weight='bold')
    fig.savefig(OUT/'crossarea_pulse_recovery.png',dpi=175);plt.close(fig)


if __name__=='__main__':main()
