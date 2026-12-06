"""Low-dimensional known-stimulus gain, fitted to designated TRAIN rows only.

The seven geometric/category features modulate an autonomous visual current.
No response-time template, real trial state, neuron identity or spike prefix is
used. A total-postrate ratio is an effective input-gain hypothesis, not a
measured transformation from cortical output to synaptic input.
"""
import numpy as np

from paired_area_followup import load

FEATURE_NAMES=('normal_x','normal_y','normal_x2_minus_y2','normal_2xy',
               'normal_z','distance_category_middle','distance_category_high')
RIDGE=.1
SHRINKS=(.25,1.)


def condition_design(names):
    """Canonical96 design is known stimulus metadata, not a neural target."""
    values=np.unique(load(names[0])['cond'],axis=0)
    if values.shape!=(96,3):raise ValueError('Expected96 slant/tilt/distance conditions')
    return values


def features(values):
    values=np.asarray(values,float)
    if values.shape!=(96,3) or not np.isfinite(values).all():raise ValueError('Finite96×3 stimulus design required')
    slant,tilt=np.deg2rad(values[:,:2]).T
    nx=np.sin(slant)*np.cos(tilt);ny=np.sin(slant)*np.sin(tilt);nz=np.cos(slant)
    levels=np.unique(values[:,2])
    if len(levels)!=3:raise ValueError('Three categorical exported distances required')
    raw=np.column_stack((nx,ny,nx*nx-ny*ny,2*nx*ny,nz,values[:,2]==levels[1],values[:,2]==levels[2]))
    mean=raw.mean(0);sd=raw.std(0)
    if np.any(sd<=1e-12):raise ValueError('Degenerate feature columns')
    return (raw-mean)/sd,mean,sd


def fit_condition(data,mask,condition_values=None):
    """Fit2area×7coefficients using only provided neural rows; no time curve."""
    mask=np.asarray(mask,bool)
    if mask.shape!=(len(data['condition']),) or not mask.any():raise ValueError('Valid nonempty TRAIN mask required')
    values=np.asarray(condition_values if condition_values is not None else data['condition_values'],float)
    X,feature_mean,feature_sd=features(values);area=data['area'];counts=data['binned_counts']
    rates=np.stack([counts[:,25:,area==a].sum((1,2))/(.5*sum(area==a)) for a in (0,1)],axis=1)
    targets=np.empty((96,2))
    for c in range(96):
        take=mask&(data['condition']==c)
        if not take.any():raise ValueError('Eachfit subset must includeall96conditions')
        targets[c]=np.average(rates[take],axis=0,weights=data['weights'][take])
    grand=targets.mean(0)
    if np.any(grand<=0):raise ValueError('Positive observed mean postrates required')
    contrast=targets/grand-1.
    coefficients=np.linalg.solve(X.T@X/96.+RIDGE*np.eye(X.shape[1]),X.T@contrast/96.)
    modulation=X@coefficients;modulation-=modulation.mean(0)
    scale=np.maximum(1.,np.max(abs(modulation),axis=0)/.5);modulation/=scale
    # Symmetric scaling preservesbothmean0 anddeclared bounds, unlike clipping
    # followedbyrenormalization, which can violate an amplitude bound.
    if not np.allclose(modulation.mean(0),0.,atol=1e-14) or np.any(abs(modulation)>.5+1e-12):raise AssertionError('Gain normalization')
    return dict(condition_values=values.copy(),features=X,feature_names=np.array(FEATURE_NAMES),
        feature_mean=feature_mean,feature_sd=feature_sd,coefficients=coefficients,
        target_post_rates_hz=targets,grand_post_rates_hz=grand,modulation=modulation,
        gain_table=1.+modulation,modulation_scale=scale,ridge=np.asarray(RIDGE),
        fit_source_rows=np.asarray(data['source_rows'])[mask],fit_groups=np.unique(data['group'][mask]))


def condition_gains(fitted,conditions,shrink=1.):
    conditions=np.asarray(conditions)
    if conditions.ndim!=1 or np.any(conditions!=conditions.astype(int)) or np.any(conditions<0) or np.any(conditions>=96):raise ValueError('Known condition IDs required')
    if not np.isfinite(shrink) or not 0<=shrink<=1:raise ValueError('Shrink in[0,1]required')
    gains=1.+float(shrink)*fitted['modulation']
    if np.any(gains<.5-1e-12) or np.any(gains>1.5+1e-12) or not np.allclose(gains.mean(0),1.,atol=1e-14):raise AssertionError('Bounded mean-one gains')
    return gains[conditions.astype(int)]
