"""Illustrate deterministic causal input states without fitting or neural data."""
import json
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import mechanistic_lif_rise as model
from mechanistic_lif_validation import sha
from two_area_spiking import write_table

OUT=model.OUT


def main():
    p=replace(model.lif.Parameters(),dt_s=.0002,start_s=-.05,end_s=.5)
    # Exact integer-step command boundaries, no empirical stimulus response.
    def boundary(time):return p.start_s+round((time-p.start_s)/p.dt_s)*p.dt_s
    pulses=tuple((boundary(on),boundary(off)-boundary(on)) for on,off in ((0.,.1),(.15,.25)))
    fig,axes=plt.subplots(2,2,figsize=(10.3,5.7),constrained_layout=True)
    flat=axes.ravel();colors=('#a5adb3','#5e99b6','#9279b5');labels=('Instant step','5 ms rise','10 ms rise')
    rows=[]
    for tau,label,color in zip((0.,.005,.01),labels,colors):
        profile=model.input_profiles(p,pulses,model.combined.MECHANISMS[3],tau)
        time=profile['times']*1000
        for ax,key in zip(flat,('rise','q_exc','exc_drive','inh_drive')):
            ax.plot(time,profile[key],color=color,lw=1.7,label=label)
        if tau==0:flat[0].plot(time,profile['stimulus'],color='#21323f',ls='--',lw=1.,label='Known command')
        for i in range(0,len(time),5):
            rows.append(dict(tau_s=tau,time_ms=float(time[i]),command=float(profile['stimulus'][i]),rise=float(profile['rise'][i]),
                q_exc=float(profile['q_exc'][i]),q_inh=float(profile['q_inh'][i]),recruitment=float(profile['recruitment'][i]),
                exc_drive=float(profile['exc_drive'][i]),inh_drive=float(profile['inh_drive'][i])))
    for ax,title,ylabel in zip(flat,('A  Known command → input state','B  Excitatory resource availability','C  Drive delivered to E cells','D  Drive delivered to I cells'),('Input state r','Resource qE','r × qE','Recruitment h')):
        ax.set(title=title,ylabel=ylabel,xlabel='Time from input arrival (ms)',xlim=(-20,400),ylim=(0,1.08))
        ax.axvspan(0,100,color='#e4e9ec',alpha=.4);ax.axvspan(150,250,color='#e4e9ec',alpha=.4)
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15)
    handles,labels=flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=8,frameon=False)
    fig.suptitle('Physical input states, before spike generation\nTwo 100 ms commands · Continuous state memory · No neural data or fitting',fontsize=12,weight='bold')
    OUT.mkdir(parents=True,exist_ok=True)
    figure=OUT/'input_rise_states.png';fig.savefig(figure,dpi=175);plt.close(fig)
    table=OUT/'input_rise_states.csv';write_table(table,rows)
    paths=[Path(__file__),Path(model.__file__),Path(model.recruitment.__file__)]
    payload=dict(script_sha256=sha(__file__),input_sha256={str(path.relative_to(model.lif.ROOT)):sha(path) for path in paths},
        output_sha256={figure.name:sha(figure),table.name:sha(table)},
        interpretation='Deterministic illustrative profile only, no recording or fit artifacts read. Amplitudes normalized; E/I currents still multiply calibrated physical amplitudes. Rise is upstream of resource/recruitment; no generated spike smoothing.')
    (OUT/'input_rise_visual_manifest.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(str(figure))


if __name__=='__main__':main()
