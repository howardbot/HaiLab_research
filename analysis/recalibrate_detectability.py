"""Larger independent null calibration after unstable 100-draw pilot.

Keep all pilot outputs; do not change model, effect sizes, or alternative draws.
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/hailab-matplotlib')
import json
import csv
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prediction_detectability import ROOT, OUT, PAIRS, load, rates, design, Pipeline, resample_blocks, FRACTIONS, wilson, table, generator_template, BACKGROUND

CALIBRATION=1000
VALIDATION=500
SEED=2600000


def main():
    with (OUT/'replicates.csv').open() as f:pilot=list(csv.DictReader(f))
    rows,summary=[],[]
    fig,axes=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
    for pi,(an,bn) in enumerate(PAIRS):
        a,b=load(an),load(bn);pair=an+'/'+bn
        y=np.column_stack([rates(a,118,0,.5),rates(b,118,0,.5)])
        baseline=np.column_stack([rates(s,118,-.2,0).mean(1) for s in [a,b]])
        d=design(a['cond'],np.arange(len(y)),True,baseline)
        _,groups=np.unique(a['cond'],axis=0,return_inverse=True)
        fitted=d@np.linalg.lstsq(d,y,rcond=None)[0];res=y-fitted;na=len(a['labels'])
        for di,(src,tgt,name) in enumerate([(slice(0,na),slice(na,None),'CIP predicts V3A'),
                                           (slice(na,None),slice(0,na),'V3A predicts CIP')]):
            pipe=Pipeline(y[:,src],d,groups,pi);sets={}
            generation_mean,generation_res=generator_template(fitted,res,src,tgt)
            for stage,repeats,offset in [('calibration',CALIBRATION,0),('validation',VALIDATION,2000)]:
                values=[]
                for rep in range(repeats):
                    seed=SEED+100000*pi+10000*di+offset+rep
                    target=generation_mean+resample_blocks(generation_res,np.random.default_rng(seed))
                    val=pipe.run(target)[0];values.append(val)
                    rows.append(dict(pair=pair,direction=name,stage=stage,repeat=rep,seed=seed,pattern_vs_mean=val))
                sets[stage]=np.array(values)
                print(f'{pair} | {name} | {stage} {repeats} finished',flush=True)
            threshold=max(0.,float(np.quantile(sets['calibration'],.95,method='higher')))
            for fraction in [0.]+FRACTIONS:
                vals=sets['validation'] if fraction==0 else np.array([float(r['pattern_vs_mean']) for r in pilot if r['pair']==pair and r['direction']==name and float(r['fraction'])==fraction])
                n=len(vals);k=int(np.sum(vals>threshold));lo,hi=wilson(k,n)
                summary.append(dict(pair=pair,direction=name,fraction=fraction,repeats=n,detection_count=k,detection_rate=k/n,
                                    MC_CI_low=lo,MC_CI_high=hi,threshold=threshold,median_increment=float(np.median(vals))))
            selected=summary[-6:]
            axes.flat[pi].errorbar([r['fraction']*100 for r in selected],[r['detection_rate']*100 for r in selected],
                                  yerr=np.maximum(0,np.array([[r['detection_rate']-r['MC_CI_low'] for r in selected],[r['MC_CI_high']-r['detection_rate'] for r in selected]]))*100,
                                  marker='o',capsize=2,label=name)
            table(OUT/'recalibration_draws.csv',rows);table(OUT/'calibrated_summary.csv',summary)
        ax=axes.flat[pi];ax.axhline(80,color='gray',ls='--',lw=1)
        ax.set(title=pair,xlabel='Injected standardized residual variance (%)',ylabel='Conditional detection rate (%)',ylim=(-3,103))
        ax.legend(fontsize=8)
    fig.savefig(OUT/'calibrated_summary.png',dpi=180);fig.savefig(OUT/'calibrated_summary.pdf');plt.close(fig)
    (OUT/'recalibration_manifest.json').write_text(json.dumps(dict(seed=SEED,calibration=CALIBRATION,validation=VALIDATION,background=BACKGROUND,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reason='Pilot independent null validation ranged 4--17%; increased null sample sizes uniformly across all directions.',
        modifications='Only null Monte Carlo counts/seeds increased; same model, effects and 100 alternative replicates retained.',
        decision='max(0, higher empirical 95th percentile); Wilson intervals conditional on calibration; not family-wise corrected.'),indent=2)+'\n')


if __name__=='__main__':main()
