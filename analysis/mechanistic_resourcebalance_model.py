"""Known-input resource balance and TRAIN-only response-shape measurements.

No observed time course is an input. The fixed reference schedule defines one
E-current multiplier per area and the hidden common pool; future schedules
must reuse those saved multipliers rather than normalize each new pulse.
"""
from dataclasses import replace

import numpy as np

import mechanistic_weakstate_experiment as weak
engine=weak.engine

PROFILE_KEYS=('stimulus','rise','q_exc','q_inh','recruitment','exc_drive','inh_drive')
SHAPE_FIELDS=('shape_valid','graph_peak_amplitude_error','graph_peak_time_error_ms','graph_postpeak_error',
    'peak_amplitude_error','peak_time_error_ms','postpeak_error','real_peak_hz','graph_peak_hz',
    'real_peak_time_ms','graph_peak_time_ms','real_baseline_hz','graph_baseline_hz',
    'real_postcontrasts_hz','graph_postcontrasts_hz','peak_height_scale_hz','postcontrast_scale_hz')


def balance_profiles(p,pulses,mechanism,tau_by_area,exc_u):
    """Preserve reference START-sample E input charge over [0,.5) seconds."""
    if not np.isfinite(exc_u) or exc_u<0:raise ValueError('Finite nonnegative E resource u required')
    if mechanism.exc_u!=4.:raise ValueError('Frozen reference must have E resource u=4')
    reference=weak.engine.regional.vector_profiles(p,pulses,mechanism,tau_by_area)
    changed=replace(mechanism,exc_u=float(exc_u))
    profile=reference if exc_u==4. else weak.engine.regional.vector_profiles(p,pulses,changed,tau_by_area)
    times=reference['times'];np.testing.assert_array_equal(times,profile['times'])
    start=round((0.-p.start_s)/p.dt_s);end=round((.5-p.start_s)/p.dt_s)
    take=np.zeros(len(times)-1,dtype=bool);take[max(start,0):min(end,len(take))]=True
    if not take.any() or p.start_s>0 or p.end_s<.5:raise ValueError('Reference must cover complete [0,.5) interval')
    ref=reference['exc_drive'][:-1][take].sum(0)*p.dt_s
    new=profile['exc_drive'][:-1][take].sum(0)*p.dt_s
    if not(np.isfinite(ref).all() and np.isfinite(new).all() and np.all(ref>0) and np.all(new>0)):
        raise ValueError('Positive finite visual E profile charge required in each area')
    return dict(exc_u=float(exc_u),reference_exc_u=4.,area_gains=np.ones(2) if exc_u==4. else ref/new,
        common_gain=1. if exc_u==4. else float(ref.sum()/new.sum()),reference_integrals_s=ref,
        new_integrals_s=new,normalization_start_s=0.,normalization_end_s=.5,
        profile=profile,reference_profile=reference,mechanism=changed)


def gain_by_unit(network,balance):
    gains=np.ones(len(network['area']));nobs=network['n_observed']
    gains[:nobs]=balance['area_gains'][network['observed_area']]
    pools=network['hidden_pool_indices']
    for a in (0,1):gains[pools[a]]=balance['area_gains'][a]
    gains[pools[4]]=balance['common_gain']
    return gains


def apply_balance(network,balance):
    """Change E visual amplitudes only, including their descriptive metadata."""
    if balance['exc_u']==4.:return network
    changed=dict(network);gains=gain_by_unit(network,balance)
    changed['visual_current_exc_pa']=network['visual_current_exc_pa']*gains
    currents=network['observed_currents'].copy();currents[2:4]*=balance['area_gains'];changed['observed_currents']=currents
    hidden=network['hidden_currents'].copy();hidden[2:4]*=balance['area_gains'];changed['hidden_currents']=hidden
    return changed


def shape_metrics(sim_counts,real_counts,area,sim_weights=None,real_weights=None):
    """Per-graph peak and signed-contrast errors from 75 fixed 10ms bins."""
    generated=np.asarray(sim_counts)
    if generated.ndim==3:generated=generated[None]
    if generated.ndim!=4 or generated.shape[2]!=75 or np.asarray(real_counts).shape[1]!=75:
        raise ValueError('Expected graph/trial/75-bin/unit simulated and trial/75-bin/unit real counts')
    if real_weights is None:real_weights=np.ones(len(real_counts))
    if sim_weights is None:sim_weights=np.ones(generated.shape[1])
    actual=weak.fit.area_curves(real_counts,area,np.asarray(real_weights))
    curves=np.asarray([weak.fit.area_curves(draw,area,sim_weights) for draw in generated])
    baseline=actual[:25].mean(0);graph_baseline=curves[:,:25].mean(1)
    real_peak=actual[28:35].max(0);graph_peak=curves[:,28:35].max(1)
    def peak_time(values):
        maxima=values.max(axis=-2,keepdims=True)
        return 35.+10.*np.argmax(values>=maxima-1e-10,axis=-2)
    real_time=peak_time(actual[28:35]);graph_time=peak_time(curves[:,28:35])
    real_contrast=np.asarray([actual[start:end].mean(0)-baseline for start,end in ((35,40),(40,45),(45,75))])
    graph_contrast=np.stack([curves[:,start:end].mean(1)-graph_baseline for start,end in ((35,40),(40,45),(45,75))],axis=1)
    peak_scale=np.maximum(abs(real_peak-baseline),5.);contrast_scale=np.maximum(abs(real_contrast),5.)
    peak_error=np.mean(abs(graph_peak-real_peak)/peak_scale,axis=1)
    time_error=np.mean(abs(graph_time-real_time),axis=1)
    contrast_error=np.sqrt(np.mean(((graph_contrast-real_contrast)/contrast_scale)**2,axis=(1,2)))
    valid=bool(np.isfinite(actual).all() and np.isfinite(curves).all() and np.isfinite(peak_error).all()
        and np.isfinite(time_error).all() and np.isfinite(contrast_error).all())
    return dict(shape_valid=valid,graph_peak_amplitude_error=peak_error,graph_peak_time_error_ms=time_error,
        graph_postpeak_error=contrast_error,peak_amplitude_error=float(peak_error.mean()),
        peak_time_error_ms=float(time_error.mean()),postpeak_error=float(contrast_error.mean()),
        real_peak_hz=real_peak,graph_peak_hz=graph_peak,real_peak_time_ms=real_time,graph_peak_time_ms=graph_time,
        real_baseline_hz=baseline,graph_baseline_hz=graph_baseline,real_postcontrasts_hz=real_contrast,
        graph_postcontrasts_hz=graph_contrast,peak_height_scale_hz=peak_scale,postcontrast_scale_hz=contrast_scale)
