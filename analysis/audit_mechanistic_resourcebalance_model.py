"""Independent known-input resource, compensation and shape calculations."""
from functools import lru_cache
import math

import numpy as np
from scipy.integrate import solve_ivp

from audit_mechanistic_adaptation import close, exact
from audit_mechanistic_crossarea import curve
from audit_mechanistic_weakstate import independent_guards as dependency_guards


@lru_cache(maxsize=128)
def independent_profile(p, pulses, mechanism, rise_tau_s, exc_u):
    """Direct independent START/midpoint recurrence, with no model API calls."""
    times=p.start_s+np.arange(round((p.end_s-p.start_s)/p.dt_s)+1)*p.dt_s
    command=np.zeros(len(times))
    for onset,duration in pulses:
        if duration<=0:raise ValueError('Positive pulse duration required')
        command+=((times>=onset)&(times<onset+duration)).astype(float)
    r=np.zeros(len(times));qe=np.ones(len(times));qi=np.ones(len(times));h=np.zeros(len(times));mid=np.zeros(len(times)-1)
    if rise_tau_s==0:r=command.copy()
    for k in range(len(times)-1):
        m=command[k] if rise_tau_s==0 else command[k]+(r[k]-command[k])*math.exp(-p.dt_s/(2*rise_tau_s))
        mid[k]=m
        ae=(1+exc_u*m)/mechanism.exc_tau_s;ee=1/(1+exc_u*m)
        qe[k+1]=ee+(qe[k]-ee)*math.exp(-ae*p.dt_s)
        ai=(1+mechanism.inh_u*m)/mechanism.inh_tau_s;ei=1/(1+mechanism.inh_u*m)
        eai=math.exp(-ai*p.dt_s);eh=math.exp(-p.dt_s/mechanism.recruitment_tau_s)
        denominator=1-ai*mechanism.recruitment_tau_s
        coefficient=(eai-eh)/denominator if abs(denominator)>=1e-9 else p.dt_s/mechanism.recruitment_tau_s*eh
        qi[k+1]=ei+(qi[k]-ei)*eai
        h[k+1]=h[k]*eh+m*(ei*(1-eh)+(qi[k]-ei)*coefficient)
        if rise_tau_s:r[k+1]=command[k]+(r[k]-command[k])*math.exp(-p.dt_s/rise_tau_s)
    return dict(times=times,stimulus=command,rise=r,rise_mid=mid,q_exc=qe,q_inh=qi,recruitment=h,exc_drive=r*qe,inh_drive=h)


def continuous_oracle(p, pulses, mechanism, rise_tau_s, exc_u):
    """High-accuracy independent coupled ODE solution across pulse boundaries."""
    times=p.start_s+np.arange(round((p.end_s-p.start_s)/p.dt_s)+1)*p.dt_s
    boundaries=sorted({p.start_s,p.end_s,*[value for on,duration in pulses for value in (on,on+duration) if p.start_s<value<p.end_s]})
    values=np.zeros((len(times),4));values[:,1:3]=1.;state=np.array([0.,1.,1.,0.])
    for left,right in zip(boundaries[:-1],boundaries[1:]):
        command=float(sum(on<=(left+right)/2<on+duration for on,duration in pulses))
        def derivative(t,y):
            r=y[0] if rise_tau_s else command
            return [(command-y[0])/rise_tau_s if rise_tau_s else 0.,
                    (1-y[1]-exc_u*r*y[1])/mechanism.exc_tau_s,
                    (1-y[2]-mechanism.inh_u*r*y[2])/mechanism.inh_tau_s,
                    (r*y[2]-y[3])/mechanism.recruitment_tau_s]
        solution=solve_ivp(derivative,(left,right),state,rtol=1e-11,atol=1e-12,dense_output=True,max_step=.001)
        if not solution.success:raise AssertionError(solution.message)
        take=(times>=left)&(times<=right)
        values[take]=solution.sol(times[take]).T
        state=solution.y[:,-1]
    if rise_tau_s==0:
        values[:,0]=sum(((times>=on)&(times<on+duration)).astype(float) for on,duration in pulses)
    return dict(times=times,rise=values[:,0],q_exc=values[:,1],q_inh=values[:,2],recruitment=values[:,3],
                exc_drive=values[:,0]*values[:,1],inh_drive=values[:,3])


def independent_balance(p,pulses_by_area,mechanism,tau_by_area,exc_u):
    before=[independent_profile(p,tuple(pulses_by_area[a]),mechanism,float(tau_by_area[a]),4.) for a in (0,1)]
    after=[independent_profile(p,tuple(pulses_by_area[a]),mechanism,float(tau_by_area[a]),float(exc_u)) for a in (0,1)]
    times=before[0]['times'];mask=(times[:-1]>=0)&(times[:-1]<.5)
    old=np.array([np.sum(row['exc_drive'][:-1][mask])*p.dt_s for row in before])
    new=np.array([np.sum(row['exc_drive'][:-1][mask])*p.dt_s for row in after])
    if not np.isfinite(np.r_[old,new]).all() or np.any(new<=0):raise ValueError('Positive finite visual-input integral required')
    gain=old/new;common=old.sum()/new.sum()
    if float(exc_u)==4.:
        exact(gain,np.ones(2),'OFF exact area gains');assert common==1.
    close(gain*new,old,'independent area input integral conservation',atol=1e-14)
    close(common*new.sum(),old.sum(),'independent common input integral conservation',atol=1e-14)
    return dict(profiles=after,reference_profiles=before,reference_integrals_s=old,candidate_integrals_s=new,
                gain_by_area=gain,common_gain=common,times=times,charge_mask=mask)


def expected_network(network,balance):
    out=dict(network)
    gain=np.r_[balance['gain_by_area'][network['observed_area']],np.repeat(balance['gain_by_area'],4),np.ones(8),np.repeat(balance['common_gain'],4)]
    out['visual_current_exc_pa']=network['visual_current_exc_pa']*gain
    out['observed_currents']=network['observed_currents'].copy()
    out['observed_currents'][2:4]*=balance['gain_by_area']
    out['hidden_currents']=network['hidden_currents'].copy()
    out['hidden_currents'][2:4]*=balance['gain_by_area']
    return out,gain


def independent_shape(draws,real,area,sim_weights=None,real_weights=None):
    if sim_weights is None:sim_weights=np.ones(len(draws[0]))
    if real_weights is None:real_weights=np.ones(len(real))
    truth=curve(real,area,real_weights)
    generated=np.array([curve(draw,area,sim_weights) for draw in draws])
    baseline=truth[:25].mean(0);graph_baseline=generated[:,:25].mean(1)
    peak=truth[28:35].max(0);graph_peak=generated[:,28:35].max(1)
    earliest=lambda x,axis:np.argmax(x>=np.max(x,axis=axis,keepdims=True)-1e-10,axis=axis)
    peak_time=35+10*earliest(truth[28:35],0)
    graph_peak_time=35+10*earliest(generated[:,28:35],1)
    peak_errors=np.mean(abs(graph_peak-peak)/np.maximum(abs(peak-baseline),5.),axis=1)
    timing_errors=np.mean(abs(graph_peak_time-peak_time),axis=1)
    windows=((35,40),(40,45),(45,75))
    contrasts=np.array([truth[left:right].mean(0)-baseline for left,right in windows])
    graph_contrasts=np.stack([generated[:,left:right].mean(1)-graph_baseline for left,right in windows],axis=1)
    contrast_errors=np.sqrt(np.mean(((graph_contrasts-contrasts)/np.maximum(abs(contrasts),5.))**2,axis=(1,2)))
    return dict(real_baseline_hz=baseline,graph_baseline_hz=graph_baseline,
                real_peak_hz=peak,graph_peak_hz=graph_peak,real_peak_time_ms=peak_time,graph_peak_time_ms=graph_peak_time,
                graph_peak_amplitude_error=peak_errors,peak_amplitude_error=float(peak_errors.mean()),
                graph_peak_time_error_ms=timing_errors,peak_time_error_ms=float(timing_errors.mean()),
                real_postcontrasts_hz=contrasts,graph_postcontrasts_hz=graph_contrasts,
                graph_postpeak_error=contrast_errors,postpeak_error=float(contrast_errors.mean()),
                peak_height_scale_hz=np.maximum(abs(peak-baseline),5.),postcontrast_scale_hz=np.maximum(abs(contrasts),5.),
                shape_valid=bool(np.isfinite(np.r_[peak_errors,timing_errors,contrast_errors]).all()))


def guards(rows,target_rates):
    answer=dependency_guards(rows,target_rates);reference=answer[0]
    for row in answer:
        for name in ('peak_amplitude','peak_time','postpeak'):
            field='peak_time_error_ms' if name=='peak_time' else name+'_error'
            row[field+'_guard_pass']=bool(row['shape_valid'] and np.isfinite(row[field]) and np.isfinite(reference[field])
                                         and row[field]<=reference[field]+1e-10)
            row['reference_control_'+field]=reference[field]
        row['eligible']=bool(row['eligible'] and all(row[field+'_guard_pass'] for field in ('peak_amplitude_error','peak_time_error_ms','postpeak_error')))
    return answer
