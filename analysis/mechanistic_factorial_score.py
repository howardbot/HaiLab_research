"""Raw-trial conditional joint-spike kernel forecast scores.

No trial is replaced by its group-condition mean before the nonlinear RBF.
Inverse-multiplicity row weights are normalized within condition/group, then
groups receive equal mass and conditions are averaged equally. RR/SS use only
different groups, so duplicate rows do not create independent repeat units.

The joint squared Hilbert distance is the mean of the two observed areas'
exact exponential-kernel spike-measure distances. Hidden neurons are excluded
by the frozen population-event reader, with explicit fixed observed readouts.
Bandwidths are weighted medians of ALL same-condition/different-group raw
REAL INNER-FIT distances. They are passed explicitly to the validation cache;
validation/model samples never tune them.

Primary kernel forecast score is SS_model-2*RS. Adding the model-independent
RR gives signed MMD. Neither number is a millisecond error, accuracy, noise
floor or causal-connectivity estimate. Group drift/reused records limit this
to descriptive conditional-mixture comparisons, not calibrated iid tests.

Kernel scoring/MMD references:
Gneiting & Raftery2007,JASA102:359-378,doi10.1198/016214506000001437.
Grettonetal2012,JMLR13:723-773,https://jmlr.org/papers/v13/gretton12a.html.
"""
from dataclasses import dataclass
import hashlib
import json

import numpy as np

import mechanistic_crossarea_timing as timing

TAUS_S=(.002,.005,.010,.020)
PRIMARY_TAU_S=.005
population_measures_from_events=timing.population_measures_from_events
real_population_events=timing.real_population_events
subset_recordings=timing.subset_recordings


@dataclass(frozen=True)
class _PreparedMeasure:
    times: np.ndarray
    weights: np.ndarray
    exponent: np.ndarray
    prefix: np.ndarray
    suffix: np.ndarray


def _taus(values):
    result=np.asarray(values,float)
    if result.ndim!=1 or not len(result) or not np.isfinite(result).all() or np.any(result<.001):
        raise ValueError('Finite time constants of at least1ms required')
    return result


def _measure(value,taus):
    times=np.asarray(value.times_s,float);weights=np.asarray(value.weights,float)
    if times.ndim!=1 or times.shape!=weights.shape or not np.isfinite(times).all() or not np.isfinite(weights).all() or np.any(weights<0):
        raise ValueError('Finite raw spike measure required')
    if np.any(times<0) or np.any(times>=.5) or np.any(np.diff(times)<0):
        raise ValueError('Measures must be sorted raw spikes in[0,.5)')
    exponent=np.exp((times[None,:]-.25)/taus[:,None])
    prefix=np.c_[np.zeros(len(taus)),np.cumsum(exponent*weights[None,:],axis=1)]
    suffix=np.c_[np.cumsum((weights[None,:]/exponent)[:,::-1],axis=1)[:,::-1],np.zeros(len(taus))]
    return _PreparedMeasure(times.copy(),weights.copy(),exponent,prefix,suffix)


def _inner(left,right):
    if not len(left.times) or not len(right.times):return np.zeros(left.exponent.shape[0])
    indices=np.searchsorted(right.times,left.times,side='right')
    return np.sum(left.weights[None,:]*(right.prefix[:,indices]/left.exponent+right.suffix[:,indices]*left.exponent),axis=1)


def _joint_inner(left,right):return .5*(_inner(left[0],right[0])+_inner(left[1],right[1]))


def _distance(left,right,left_norm,right_norm):
    value=left_norm+right_norm-2*_joint_inner(left,right)
    if np.any(value < -1e-8):raise FloatingPointError('Negative exact joint squared distance')
    return np.maximum(value,0.)


def _population(measures,condition,groups,weights,taus,required_conditions=None):
    n=len(measures);condition=np.asarray(condition);groups=np.asarray(groups)
    weights=np.ones(n) if weights is None else np.asarray(weights,float)
    if condition.shape!=(n,) or groups.shape!=(n,) or weights.shape!=(n,) or n<1 or not np.isfinite(weights).all() or np.any(weights<=0):
        raise ValueError('Complete raw-trial condition/group/positive-weight design required')
    if np.any(condition!=condition.astype(int)) or np.any(groups!=groups.astype(int)):
        raise ValueError('Condition/group labels must be integers')
    condition=condition.astype(int);groups=groups.astype(int)
    required=set(np.unique(condition)) if required_conditions is None else set(map(int,required_conditions))
    if set(np.unique(condition))!=required:raise ValueError('Every required condition must be present, no extras')
    prepared=[];norms=[]
    for row in measures:
        if len(row)!=2:raise ValueError('Exactly two observed-area measures required per raw trial')
        value=tuple(_measure(row[a],taus) for a in (0,1));prepared.append(value);norms.append(_joint_inner(value,value))
    norms=np.asarray(norms);population={}
    for cond in sorted(required):
        indices=np.flatnonzero(condition==cond);g=groups[indices];group_values=np.unique(g)
        if len(group_values)<2:raise ValueError('Two independent repeat groups per condition required;96trials alone are insufficient')
        w=np.zeros(len(indices))
        for group in group_values:
            take=g==group;w[take]=weights[indices[take]]/weights[indices[take]].sum()/len(group_values)
        population[int(cond)]=dict(trials=[prepared[i] for i in indices],norms=norms[indices],weights=w,groups=g.copy(),
            n_raw_rows=len(indices),n_groups=len(group_values))
    return population


def _off_group_mean(matrix,population):
    weights=population['weights'];groups=population['groups'];mask=groups[:,None]!=groups[None,:]
    pair_weights=weights[:,None]*weights[None,:]*mask;total=float(pair_weights.sum())
    if total<=0:raise ValueError('Independent repeat-group pairs required')
    return np.einsum('ij,kij->k',pair_weights/total,matrix)


def _distances(left,right,symmetric=False):
    nl=len(left['trials']);nr=len(right['trials']);nt=left['norms'].shape[1]
    matrix=np.zeros((nt,nl,nr))
    for i in range(nl):
        for j in range(i if symmetric else nr):
            d=_distance(left['trials'][i],right['trials'][j],left['norms'][i],right['norms'][j])
            matrix[:,i,j]=d
            if symmetric:matrix[:,j,i]=d
    return matrix


def _weighted_median(values,weights):
    values=np.asarray(values,float);weights=np.asarray(weights,float)
    if not len(values) or values.shape!=weights.shape or np.any(weights<=0):raise ValueError('Positive weighted distances required')
    order=np.argsort(values,kind='stable');v=values[order];w=weights[order]
    # Midpoint at an exact half-mass boundary reproduces the ordinary median
    # for equally weighted even samples without changing nonlinear trial data.
    cumulative=np.cumsum(w);half=.5*float(w.sum());index=int(np.searchsorted(cumulative,half,side='left'))
    if index+1<len(v) and np.isclose(cumulative[index],half,rtol=1e-12,atol=1e-15):return float(.5*(v[index]+v[index+1]))
    return float(v[index])


def prepare_bandwidth(measures,condition,groups,weights=None,taus_s=(PRIMARY_TAU_S,),required_conditions=None):
    """Pass REAL INNER-FIT raw trials only; no validation/simulation argument."""
    taus=_taus(taus_s);population=_population(measures,condition,groups,weights,taus,required_conditions)
    values=[];pair_weights=[];raw_pairs=0;group_pairs=0;fingerprint=hashlib.sha256()
    for cond,p in population.items():
        matrix=_distances(p,p,True);i,j=np.triu_indices(p['n_raw_rows'],1);keep=p['groups'][i]!=p['groups'][j];i=i[keep];j=j[keep]
        w=p['weights'][i]*p['weights'][j];w=w/w.sum()/len(population)
        values.append(matrix[:,i,j]);pair_weights.extend(w);raw_pairs+=len(i);group_pairs+=p['n_groups']*(p['n_groups']-1)//2
        fingerprint.update(np.asarray([cond],np.int64).tobytes());fingerprint.update(p['groups'].astype(np.int64).tobytes());fingerprint.update(p['weights'].tobytes())
        for trial in p['trials']:
            for value in trial:fingerprint.update(value.times.tobytes());fingerprint.update(value.weights.tobytes())
    values=np.concatenate(values,axis=1);band=np.array([_weighted_median(row,pair_weights) for row in values])
    return dict(taus_s=taus.tolist(),bandwidth_squared=band.tolist(),defined=(band>0).tolist(),
        training_raw_cross_group_pairs=raw_pairs,training_repeat_group_pairs=group_pairs,training_conditions=len(population),
        training_source_fingerprint=fingerprint.hexdigest(),
        rule='weightedmedian_ALLrawtrial_samecondition_DIFFERENTgroups_jointd2; equalcondition/equalgroup/within-groupinverseweights; RBF=exp(-d2/(2*b2)); no trial-measure averaging')


def _kernel(distances,bandwidth):
    band=np.asarray(bandwidth['bandwidth_squared'],float);defined=np.asarray(bandwidth['defined'],bool)
    answer=np.full_like(distances,np.nan)
    for k,b in enumerate(band):
        if defined[k]:answer[k]=np.exp(-distances[k]/(2.*b))
    return answer


def prepare_reference(measures,condition,groups,weights,bandwidth,required_conditions=None):
    """Cache REAL validation (or evaluation) trials under passed FIT bandwidth."""
    bandwidth=json.loads(json.dumps(bandwidth));taus=_taus(bandwidth['taus_s'])
    band=np.asarray(bandwidth['bandwidth_squared'],float);defined=np.asarray(bandwidth['defined'],bool)
    if band.shape!=taus.shape or defined.shape!=taus.shape or not np.isfinite(band).all() or np.any(band<0) or not np.array_equal(defined,band>0):
        raise ValueError('Inconsistent frozen bandwidth metadata')
    population=_population(measures,condition,groups,weights,taus,required_conditions)
    for p in population.values():p['rr']=_off_group_mean(_kernel(_distances(p,p,True),bandwidth),p)
    return dict(population=population,taus_s=taus,bandwidth=bandwidth,required_conditions=np.array(sorted(population),int),
        scope='Rawtrial RBF reference only; no bandwidth learning or empirical input to generator')


def score(reference,sim_measures,condition,groups,weights=None):
    """Return equal-condition SS-2RS and signed MMD; SS excludes same group."""
    taus=np.asarray(reference['taus_s']);population=_population(sim_measures,condition,groups,weights,taus,reference['required_conditions'])
    rows=[]
    for cond,r in reference['population'].items():
        s=population[cond];ss=_off_group_mean(_kernel(_distances(s,s,True),reference['bandwidth']),s)
        cross=_kernel(_distances(r,s),reference['bandwidth']);rs=np.einsum('i,j,kij->k',r['weights'],s['weights'],cross)
        for k,tau in enumerate(taus):
            defined=bool(reference['bandwidth']['defined'][k]);kernel_score=float(ss[k]-2*rs[k]) if defined else None
            rr=float(r['rr'][k]) if defined else None
            rows.append(dict(condition=int(cond),tau_s=float(tau),bandwidth_squared=float(reference['bandwidth']['bandwidth_squared'][k]),defined=defined,
                real_raw_trials=r['n_raw_rows'],real_repeat_groups=r['n_groups'],sim_raw_trials=s['n_raw_rows'],sim_repeat_groups=s['n_groups'],
                rr=rr,ss=float(ss[k]) if defined else None,rs=float(rs[k]) if defined else None,
                kernel_score=kernel_score,mmd=rr+kernel_score if defined else None))
    summaries=[]
    for tau in taus:
        take=[row for row in rows if row['tau_s']==float(tau)];defined=all(row['defined'] for row in take)
        summary=dict(tau_s=float(tau),conditions=len(take),defined=defined,
            **{key:float(np.mean([row[key] for row in take])) if defined else None for key in ('rr','ss','rs','kernel_score','mmd')})
        summaries.append(summary)
    result=dict(condition_rows=rows,summary_rows=summaries,bandwidth=reference['bandwidth'],
        scope='Rawtrial weighted different-group kernel forecast score; lower better in expectation under declared conditional-mixture target, not milliseconds/accuracy/causal structure. Signed finite-sample MMD retained; group drift/reused data preclude automatic iid-test claims.')
    if len(taus)==1:result['score']=summaries[0]['kernel_score'];result['mmd']=summaries[0]['mmd'];result['defined']=summaries[0]['defined']
    return result
