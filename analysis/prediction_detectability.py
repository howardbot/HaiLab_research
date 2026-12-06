"""Conditional semi-synthetic sensitivity of the existing prediction pipeline.

This is not an upper confidence bound on actual coupling or biological power.
All nuisance/response parameters and model choices are refit within CV for each
synthetic target. Fixed source/design linear algebra is cached, and equivalence
to the original observed-data implementation is checked before simulations.
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/hailab-matplotlib')
import json
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paired_area_followup import ROOT, PAIRS, load, rates, design
from population_prediction import outer_folds, inner_folds, scale_train, ALPHAS, CANDIDATES, MEAN_CANDIDATES
from tuning_shared_variability import table

BACKGROUND=os.environ.get('HAILAB_SIM_BACKGROUND','independent')
assert BACKGROUND in ['independent','mean']
OUT=ROOT/'results'/('prediction_detectability_mean_background' if BACKGROUND=='mean' else 'prediction_detectability')
SEED=20260929
REPEATS=100
FRACTIONS=[.005,.01,.03,.05,.10]


class Part:
    def __init__(self,source,d,train,test):
        self.train,self.test=train,test
        self.dt,self.dv=d[train],d[test]
        self.pinv=np.linalg.pinv(self.dt)
        beta=self.pinv@source[train]
        xr,xv=source[train]-self.dt@beta,source[test]-self.dv@beta
        x,xt=scale_train(xr,xv)
        m,mt=scale_train(xr.mean(1,keepdims=True),xv.mean(1,keepdims=True))
        self.features={}
        for kind,xx,xxv in [('pattern',x,xt),('mean',m,mt)]:
            self.features[kind]=[]
            for alpha in ALPHAS:
                gram=xx.T@xx+len(xx)*alpha*np.eye(xx.shape[1])
                self.features[kind].append((gram,np.linalg.solve(gram,xx.T),xxv))

    def predictions(self,target,kind):
        beta=self.pinv@target[self.train]
        yr=target[self.train]-self.dt@beta
        yv=target[self.test]-self.dv@beta
        y,yt=scale_train(yr,yv)
        predictions={(0,0.):np.zeros_like(yt)}
        ranks=[1,2,3] if kind=='pattern' else [1]
        for alpha,(gram,operator,xt) in zip(ALPHAS,self.features[kind]):
            b=operator@y
            _,v=np.linalg.eigh(b.T@gram@b)
            for rank in ranks:
                vr=v[:,-min(rank,y.shape[1]):]
                predictions[(rank,alpha)]=xt@b@vr@vr.T
        return yt,predictions


class Pipeline:
    def __init__(self,source,d,groups,pair_index):
        self.parts=[]
        for fold,tr,te in outer_folds(len(source)):
            inner=[Part(source,d,it,iv) for it,iv in inner_folds(tr,groups,20260928+pair_index*10+fold)]
            self.parts.append((Part(source,d,tr,te),inner))

    def run(self,target):
        totals=np.zeros(3)
        for outer,inners in self.parts:
            for ki,kind in enumerate(['mean','pattern']):
                choices=MEAN_CANDIDATES if kind=='mean' else CANDIDATES
                scores=np.zeros(len(choices))
                for inner in inners:
                    yt,ps=inner.predictions(target,kind)
                    scores += [np.sum((yt-ps[c])**2) for c in choices]
                best=choices[int(np.argmin(scores))]
                yt,ps=outer.predictions(target,kind)
                totals[ki+1]+=np.sum((yt-ps[best])**2)
                if ki==0:totals[0]+=np.sum(yt**2)
        return np.array([1-totals[2]/totals[1],1-totals[2]/totals[0],1-totals[1]/totals[0]])


def resample_blocks(res,rng,block=25):
    n=len(res)
    starts=rng.integers(n,size=int(np.ceil(n/block)))
    ids=((starts[:,None]+np.arange(block))%n).ravel()[:n]
    return res[ids]


def construct_axis(source_res,rng):
    xx=(source_res-source_res.mean(0))/source_res.std(0)
    z=xx@rng.normal(size=xx.shape[1])
    m=source_res.mean(1)
    z-=m*(m@z)/(m@m)
    z-=z.mean()
    return z/z.std()


def generator_template(fitted,res,src,tgt,background=BACKGROUND):
    """Keep an empirical mean-only cross-area component in the second scenario."""
    mean=fitted[:,tgt].copy();noise=res[:,tgt].copy()
    if background=='mean':
        m=res[:,src].mean(1,keepdims=True)
        shared=m@np.linalg.lstsq(m,noise,rcond=None)[0]
        mean+=shared;noise-=shared
    return mean,noise


def wilson(k,n,z=1.96):
    p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half,center+half


def lag1(res):
    return float(np.mean([np.corrcoef(res[:-1,j],res[1:,j])[0,1] for j in range(res.shape[1])]))


def main():
    import csv
    OUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'results/population_prediction/summary.csv').open() as f:
        original={(r['pair'],r['direction']):r for r in csv.DictReader(f)}
    rows,summary,checks,hashes=[],[],[],{}
    fig,axes=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
    for pi,(an,bn) in enumerate(PAIRS):
        a,b=load(an),load(bn);pair=an+'/'+bn
        hashes.update({an:a['sha256'],bn:b['sha256']})
        y=np.column_stack([rates(a,118,0,.5),rates(b,118,0,.5)])
        baseline=np.column_stack([rates(s,118,-.2,0).mean(1) for s in [a,b]])
        d=design(a['cond'],np.arange(len(y)),True,baseline)
        _,groups=np.unique(a['cond'],axis=0,return_inverse=True)
        fitted=d@np.linalg.lstsq(d,y,rcond=None)[0];res=y-fitted
        na=len(a['labels'])
        for di,(src,tgt,name) in enumerate([(slice(0,na),slice(na,None),'CIP predicts V3A'),
                                           (slice(na,None),slice(0,na),'V3A predicts CIP')]):
            pipe=Pipeline(y[:,src],d,groups,pi)
            actual=pipe.run(y[:,tgt])
            ref=original[pair,name]
            error=float(np.max(abs(actual-np.array([float(ref[k]) for k in ['pattern_vs_mean','pattern_vs_nuisance','mean_vs_nuisance']]))))
            assert error<1e-9,('Cached pipeline mismatch',error)
            generation_mean,target_res=generator_template(fitted,res,src,tgt)
            sd=target_res.std(0)
            seed=SEED+100000*pi+10000*di
            bylevel={};diagnostics=[]
            for li,(label,fraction) in enumerate([('null_calibration',0.),('null_validation',0.)]+[(str(f),f) for f in FRACTIONS]):
                values=[]
                for rep in range(REPEATS):
                    rng=np.random.default_rng(seed+li*1000+rep)
                    noise=resample_blocks(target_res,rng)
                    z=construct_axis(res[:,src],rng)
                    loading=rng.choice([-1.,1.],size=sd.size)
                    injected=np.sqrt(fraction)*z[:,None]*loading*sd
                    generated=np.sqrt(1-fraction)*noise+injected
                    target=generation_mean+generated
                    stat=pipe.run(target)
                    values.append(stat[0])
                    rows.append(dict(pair=pair,direction=name,scenario=label,fraction=fraction,repeat=rep,
                                     seed=seed+li*1000+rep,pattern_vs_mean=stat[0],pattern_vs_nuisance=stat[1],mean_vs_nuisance=stat[2]))
                    if li==1:
                        diagnostics.append((np.mean(generated.var(0)/sd**2),lag1(generated)))
                bylevel[label]=np.array(values)
                print(f'{pair} | {name} | {label} finished ({REPEATS} runs)',flush=True)
            threshold=max(0.,float(np.quantile(bylevel['null_calibration'],.95,method='higher')))
            for label,fraction in [('null_validation',0.)]+[(str(f),f) for f in FRACTIONS]:
                vals=bylevel[label];k=int(np.sum(vals>threshold));lo,hi=wilson(k,REPEATS)
                summary.append(dict(pair=pair,direction=name,fraction=fraction,repeats=REPEATS,
                                    detection_count=k,detection_rate=k/REPEATS,MC_CI_low=lo,MC_CI_high=hi,
                                    threshold=threshold,median_increment=float(np.median(vals)),
                                    increment_p05=float(np.quantile(vals,.05)),increment_p95=float(np.quantile(vals,.95))))
            checks.append(dict(pair=pair,direction=name,cached_pipeline_max_abs_error=error,
                               observed_pattern_vs_mean=float(actual[0]),real_mean_lag1=lag1(target_res),
                               null_mean_lag1=float(np.mean(np.asarray(diagnostics)[:,1])),
                               null_mean_variance_ratio=float(np.mean(np.asarray(diagnostics)[:,0]))))
            selected=summary[-6:]
            axes.flat[pi].plot([r['fraction']*100 for r in selected],[r['detection_rate']*100 for r in selected],marker='o',label=name)
            table(OUT/'replicates.csv',rows);table(OUT/'summary.csv',summary);table(OUT/'checks.csv',checks)
        ax=axes.flat[pi];ax.axhline(80,color='gray',ls='--',lw=1)
        ax.set(title=pair,xlabel='Injected standardized residual variance (%)',ylabel='Conditional detection rate (%)',ylim=(-3,103))
        ax.legend(fontsize=8)
    fig.savefig(OUT/'summary.png',dpi=180);fig.savefig(OUT/'summary.pdf');plt.close(fig)
    manifest=dict(seed=SEED,repeats=REPEATS,fractions=FRACTIONS,source_sha256=hashes,background=BACKGROUND,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  numpy_version=np.__version__,calibration='Independent 100 null draws; max(0, empirical higher 95th percentile)',
                  statistic='Nested held-out pattern-vs-mean relative SSE reduction',
                  uncertainty='Wilson 95% Monte Carlo intervals conditional on calibrated threshold',
                  generation='Fixed empirical source; full-data fitted nuisance means; optional fitted source-mean component retained; independent remaining target residual 25-trial circular block bootstrap; random rank-1 signal',
                  effect='f is nominal variance fraction of remaining target residual budget after nuisance and (in mean background) scalar source-mean component; not fraction along latent axis or observed CV gain',
                  axes='Random standardized-source linear combination globally orthogonal to raw-Hz source mean; target loadings random +/- 1',
                  limitations=['not a bound on real coupling','not a biological population power analysis','conditional on fitted empirical nuisance/noise templates',
                               'target conditional heteroskedasticity/nonstationarity may be disrupted','real-valued residual simulation, not spike generation',
                               'global mean orthogonality need not hold in each fold','100-draw calibration threshold uncertain; no multiple-testing correction',
                               'only incremental rank-1 structure beyond source mean in 0--500 ms tested'])
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
