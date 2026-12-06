"""Show autonomous regional paired-pulse predictions without claiming real validation."""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import ROOT

OUT=ROOT/'results/mechanistic_regional_pulses'
GAPS=(.05,.15,.30)


def ratio(rows):
    first=np.mean([float(row['first_evoked_mean_count']) for row in rows])
    second=np.mean([float(row['second_increment_mean_count']) for row in rows])
    return second/first if first>0 else np.nan


def main():
    with (OUT/'area_incremental_response.csv').open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    fig,axes=plt.subplots(1,2,figsize=(8.7,4.1),constrained_layout=True)
    for ax,area in zip(axes,('CIP','V3A')):
        area_rows=[row for row in rows if row['area']==area]
        for pair in sorted({row['pair'] for row in area_rows}):
            values=[]
            for gap in GAPS:
                take=[row for row in area_rows if row['pair']==pair and np.isclose(float(row['gap_s']),gap)]
                assert len(take)==2
                values.append(ratio(take))
            ax.plot([50,150,300],values,color='#bbc3c8',lw=1.,alpha=.9)
        values=[]
        for gap in GAPS:
            take=[row for row in area_rows if np.isclose(float(row['gap_s']),gap)]
            assert len(take)==8
            values.append(ratio(take))
        ax.plot([50,150,300],values,color='#17816f',marker='o',lw=2.2,label='Pooled across four recording pairs')
        for x,y in zip((50,150,300),values):
            if np.isfinite(y):ax.annotate(f'{y:.2f}',(x,y),xytext=(0,6),textcoords='offset points',ha='center',fontsize=9)
        ax.axhline(1,color='#7f8992',lw=.8,ls='--')
        ax.set(title=area,xlabel='Gap between 100 ms pulses (ms)',xticks=[50,150,300])
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.margins(y=.2)
    axes[0].set_ylabel('Second incremental response / first effect')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',frameon=False,fontsize=9)
    fig.suptitle('Regional network: recovery between two visual pulses\nModel predictions · Thin lines: individual pairs · No matching real pulse data',fontsize=11,weight='bold')
    fig.savefig(OUT/'regional_pulse_recovery.png',dpi=175);plt.close(fig)


if __name__=='__main__':main()
