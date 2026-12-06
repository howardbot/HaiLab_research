"""Nested held-out low-rank inter-area prediction, fixed 0--500 ms window.

Regularization and rank are selected inside each outer training fold. Every
neural nuisance fit and scaling parameter is estimated on training rows only.
Directional prediction here does not mean causal direction.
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
from tuning_shared_variability import table

OUT = ROOT/'results'/'population_prediction'
SEED = 20260928
ALPHAS = [.001, .01, .1, 1., 10.]
CANDIDATES = [(0,0.)]+[(r,a) for r in [1,2,3] for a in ALPHAS]
MEAN_CANDIDATES = [(0,0.)]+[(1,a) for a in ALPHAS]


def outer_folds(n):
    for fold in range(5):
        test = (np.arange(n)//25)%5 == fold
        train = np.convolve(test.astype(int),np.ones(11,int),mode='same') == 0
        yield fold,train,test


def inner_folds(train,groups,seed):
    """Condition-balanced inner validation; outer test remains time buffered."""
    rng = np.random.default_rng(seed)
    allocation = np.full(len(train),-1)
    for g in np.unique(groups):
        ids = np.flatnonzero(train & (groups == g))
        assert len(ids)>=1
        # Embargoes can leave only 1--2 trials for a condition. A singleton
        # stays in inner training so its condition is never extrapolated.
        if len(ids)>1:
            allocation[rng.permutation(ids)] = (np.arange(len(ids))+rng.integers(3))%3
    for k in range(3):
        yield train & (allocation != k),train & (allocation == k)


def residual_split(y,d,train,test):
    assert np.all(d[train,:96].sum(0)>0), 'Missing training condition'
    beta = np.linalg.lstsq(d[train],y[train],rcond=None)[0]
    return y[train]-d[train]@beta,y[test]-d[test]@beta


def scale_train(x,xt):
    mu,sd=x.mean(0),x.std(0)
    sd=np.where(sd>1e-9,sd,1.)
    return (x-mu)/sd,(xt-mu)/sd


def coefficients(x,y,rank,alpha):
    if rank==0: return np.zeros((x.shape[1],y.shape[1]))
    gram=x.T@x+len(x)*alpha*np.eye(x.shape[1])
    b=np.linalg.solve(gram,x.T@y)
    # Reduced-rank ridge via the metric of the penalized training objective.
    _,vectors=np.linalg.eigh(b.T@gram@b)
    v=vectors[:,-min(rank,y.shape[1]):]
    return b@v@v.T


def prepared(y,d,train,test,source,target):
    tr,te=residual_split(y,d,train,test)
    x,xt=scale_train(tr[:,source],te[:,source])
    yy,yt=scale_train(tr[:,target],te[:,target])
    m,mt=scale_train(tr[:,source].mean(1,keepdims=True),te[:,source].mean(1,keepdims=True))
    return x,xt,yy,yt,m,mt


def choose_model(parts,kind):
    choices=CANDIDATES if kind=='pattern' else MEAN_CANDIDATES
    loss=np.zeros(len(choices))
    for x,xt,y,yt,m,mt in parts:
        if kind=='mean':x,xt=m,mt
        for k,(rank,alpha) in enumerate(choices):
            loss[k]+=np.sum((yt-xt@coefficients(x,y,rank,alpha))**2)
    return choices[int(np.argmin(loss))]


def conditional_interval(loss0,loss1,seed,draws=2000):
    """Paired circular block bootstrap of fixed out-of-fold losses.

    Conditional on fitted models/folds; does NOT refit model selection and is
    not a complete uncertainty interval or a biological-replication test.
    """
    rng=np.random.default_rng(seed);n=len(loss0)
    starts=rng.integers(n,size=(draws,int(np.ceil(n/25))))
    ids=((starts[:,:,None]+np.arange(25))%n).reshape(draws,-1)[:,:n]
    values=1-loss1[ids].sum(1)/loss0[ids].sum(1)
    return np.quantile(values,[.025,.975])


def audit(a,b):
    e=a['ev']; rt=e[190]-e[120]
    fields=a['trials'][0]._fieldnames
    return dict(pair=a['name']+'/'+b['name'],trials=len(rt),
                finite_intervals=int(np.isfinite(rt).sum()),positive_intervals=int((rt>0).sum()),
                interval_min_ms=float(np.nanmin(rt)*1000),interval_median_ms=float(np.nanmedian(rt)*1000),
                interval_max_ms=float(np.nanmax(rt)*1000),interval_under_50ms=int((rt<.05).sum()),
                interval_under_80ms=int((rt<.08).sum()),
                stimulus_window_ends_before_190=bool(np.all(e[118]+.5<e[190])),
                timing_matches_between_areas=bool(np.allclose(e[190],b['ev'][190],equal_nan=True)),
                trials_with_reward_event=int(np.isfinite(e[140]).sum()),
                direct_choice_field=bool(any('choice' in f.lower() for f in fields)),
                repeated_190_trials=sum(np.count_nonzero(np.asarray(t.EID)==190)!=1 for t in a['trials']),
                behavioral_interpretation='Event interval only; detector and go-cue interpretation unverified; reward absence is not verified incorrect choice')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    summaries,foldrows,audits,hashes=[],[],[],{}
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for pi,(an,bn) in enumerate(PAIRS):
        a,b=load(an),load(bn);pair=an+'/'+bn
        assert np.array_equal(a['cond'],b['cond'])
        assert np.allclose(a['ev'][118],b['ev'][118],atol=1e-9,rtol=0)
        hashes.update({an:a['sha256'],bn:b['sha256']});audits.append(audit(a,b))
        y=np.column_stack([rates(a,118,0,.5),rates(b,118,0,.5)])
        baseline=np.column_stack([rates(s,118,-.2,0).mean(1) for s in [a,b]])
        d=design(a['cond'],np.arange(len(y)),True,baseline)
        assert np.all(np.isfinite(y)) and np.all(np.isfinite(d))
        _,groups=np.unique(a['cond'],axis=0,return_inverse=True)
        na=len(a['labels']);predictions={}
        for di,(source,target,name) in enumerate([(slice(0,na),slice(na,None),'CIP predicts V3A'),
                                                  (slice(na,None),slice(0,na),'V3A predicts CIP')]):
            losses=np.zeros((len(y),3));foldid=np.full(len(y),-1)
            for fold,train,test in outer_folds(len(y)):
                parts=[prepared(y,d,tr,te,source,target) for tr,te in inner_folds(train,groups,SEED+pi*10+fold)]
                rank,alpha=choose_model(parts,'pattern');mr,ma=choose_model(parts,'mean')
                x,xt,yy,yt,m,mt=prepared(y,d,train,test,source,target)
                pp=xt@coefficients(x,yy,rank,alpha);pm=mt@coefficients(m,yy,mr,ma)
                losses[test]=np.column_stack([np.sum(yt**2,1),np.sum((yt-pm)**2,1),np.sum((yt-pp)**2,1)])
                foldid[test]=fold
                sums=losses[test].sum(0)
                foldrows.append(dict(pair=pair,direction=name,fold=fold,n_train=int(train.sum()),n_test=int(test.sum()),
                                     pattern_rank=rank,pattern_alpha=alpha,mean_rank=mr,mean_alpha=ma,
                                     pattern_vs_nuisance=float(1-sums[2]/sums[0]),mean_vs_nuisance=float(1-sums[1]/sums[0]),
                                     pattern_vs_mean=float(1-sums[2]/sums[1])))
            assert np.all(foldid>=0)
            total=losses.sum(0);ci=conditional_interval(losses[:,1],losses[:,2],SEED+pi*2+di)
            relevant=foldrows[-5:]
            row=dict(pair=pair,direction=name,pattern_vs_nuisance=float(1-total[2]/total[0]),
                     mean_vs_nuisance=float(1-total[1]/total[0]),pattern_vs_mean=float(1-total[2]/total[1]),
                     conditional_CI_low=float(ci[0]),conditional_CI_high=float(ci[1]),
                     folds_pattern_beats_mean=sum(r['pattern_vs_mean']>0 for r in relevant),
                     folds_pattern_beats_nuisance=sum(r['pattern_vs_nuisance']>0 for r in relevant),
                     selected_ranks=';'.join(str(r['pattern_rank']) for r in relevant))
            summaries.append(row);print(json.dumps(row),flush=True)
            predictions['losses_'+str(di)]=losses
            predictions['folds_'+str(di)]=foldid
        np.savez_compressed(OUT/(an+'_'+bn+'.npz'),**predictions)
        ax=axes.flat[pi];rs=summaries[-2:];xx=np.arange(2)
        ax.bar(xx-.18,[r['mean_vs_nuisance']*100 for r in rs],.36,label='Source population mean')
        ax.bar(xx+.18,[r['pattern_vs_nuisance']*100 for r in rs],.36,label='Low-rank population pattern')
        ax.axhline(0,color='black',lw=.8);ax.set_xticks(xx,['CIP predicts V3A','V3A predicts CIP'])
        ax.set_title(pair);ax.set_ylabel('Held-out error reduction (%)')
        if pi==0:ax.legend(fontsize=8)
    table(OUT/'summary.csv',summaries);table(OUT/'folds.csv',foldrows);table(OUT/'behavior_audit.csv',audits)
    fig.savefig(OUT/'summary.png',dpi=180);fig.savefig(OUT/'summary.pdf');plt.close(fig)
    manifest=dict(seed=SEED,source_sha256=hashes,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  window=[0,.5],anchor=118,outer='5 folds, cyclic 25-trial blocks, 5-trial buffer',
                  inner='3 condition-balanced folds in outer training data, no inner temporal buffer',
                  pattern_candidates=CANDIDATES,mean_candidates=MEAN_CANDIDATES,
                  target_metric='Sum of squared per-unit residuals standardized by outer-training residual SD; all units equal weight',
                  controls='Full conditions, piecewise linear drift, two area population baselines (-.2,0)',
                  uncertainty='2000 block-25 bootstrap draws of fixed held-out losses; conditional only',
                  limitations=['one animal','possible repeated neurons across recordings','simultaneous prediction is not causality',
                               'rank selected for prediction is not anatomical dimension','no neuron-wise independent tests',
                               'no behavioral prediction until timing/choice interpretation verified'],numpy_version=np.__version__)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
