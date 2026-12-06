"""Weighted raw-event short-ISI metrics for the new fast-burst experiment.

Each interval is between consecutive spikes of one observed unit in one trial;
both events must be inside the stated half-open phase. ISI fractions pool the
balanced weighted interval counts within each area; densities are intervals
per observed-unit second. Real/synthetic cell identities are never matched.
"""
from functools import lru_cache

import numpy as np

from mechanistic_factorial_timing_report import balanced_weights
from paired_area_followup import load

PHASES=('pre','early','late','post')
WINDOWS_S=np.array([[-.25,0.],[0.,.15],[.15,.5],[0.,.5]])
THRESHOLDS_S=np.array([.001,.002,.005,.010,.020,.050])
BAND_EDGES_S=np.array([0.,.002,.005,.010,.020])
BAND_LABELS=('<2ms','2-5ms','5-10ms','10-20ms')
PRIMARY_THRESHOLD_INDEX=3


def _finish(spike_count,interval_count,short_count,band_count,n_units):
    durations=np.diff(WINDOWS_S,axis=1).ravel()[:,None]
    exposure=durations*np.asarray(n_units)[None,:]
    probability=np.divide(short_count,interval_count[...,None],out=np.full_like(short_count,np.nan,dtype=float),where=interval_count[...,None]>0)
    bands=np.divide(band_count,interval_count[...,None],out=np.full_like(band_count,np.nan,dtype=float),where=interval_count[...,None]>0)
    return dict(spike_count=np.asarray(spike_count,float),interval_count=np.asarray(interval_count,float),
        short_interval_count=np.asarray(short_count,float),band_interval_count=np.asarray(band_count,float),
        isi_probability=probability,band_probability=bands,
        isi_density=np.asarray(short_count)/exposure[...,None],band_density=np.asarray(band_count)/exposure[...,None],
        interval_density=np.asarray(interval_count)/exposure,rate_hz=np.asarray(spike_count)/exposure,
        n_observed_by_area=np.asarray(n_units,int),phase_names=PHASES,windows_s=WINDOWS_S.copy(),
        thresholds_s=THRESHOLDS_S.copy(),band_edges_s=BAND_EDGES_S.copy())


def generated(result,network,condition,groups,weights,p):
    """Evaluate one actual graph; E rates refer only to synthetic observed E."""
    condition=np.asarray(condition);groups=np.asarray(groups);weights=np.asarray(weights,float)
    w=balanced_weights(condition,groups,weights);n_trials=len(w)
    readout=np.asarray(network['readout_indices'],int);area=np.asarray(network['area'])[readout]
    inhibitory=np.asarray(network['inhibitory'],bool)[readout]
    if set(area)!={0,1} or len(np.unique(readout))!=len(readout):raise ValueError('Unique observed readout in two areas required')
    fullunit=np.asarray(result['spike_unit'],int);trial=np.asarray(result['spike_trial'],int);step=np.asarray(result['spike_step'],np.int64)
    if not(len(fullunit)==len(trial)==len(step)) or np.any((trial<0)|(trial>=n_trials)):raise ValueError('Invalid raw event arrays')
    lookup=np.full(len(network['area']),-1,int);lookup[readout]=np.arange(len(readout))
    if np.any((fullunit<0)|(fullunit>=len(lookup))):raise ValueError('Invalid full-network unit index')
    observed=lookup[fullunit];take=observed>=0;u=observed[take];tr=trial[take];st=step[take]
    key=tr*len(readout)+u;order=np.lexsort((st,key));u=u[order];tr=tr[order];st=st[order];key=key[order]
    same=np.diff(key)==0;left=st[:-1][same];right=st[1:][same];gap=right-left;ga=area[u[1:][same]];gw=w[tr[1:][same]]
    bounds=np.rint((WINDOWS_S-p.start_s)/p.dt_s).astype(np.int64)
    if not np.allclose(p.start_s+bounds*p.dt_s,WINDOWS_S,rtol=0,atol=1e-12):raise ValueError('Phase boundaries must lie on integration clock')
    threshold=np.rint(THRESHOLDS_S/p.dt_s).astype(np.int64);edges=np.rint(BAND_EDGES_S/p.dt_s).astype(np.int64)
    if not np.allclose(threshold*p.dt_s,THRESHOLDS_S,rtol=0,atol=1e-12):raise ValueError('Thresholds must lie on integration clock')
    count=np.zeros((4,2));den=np.zeros((4,2));num=np.zeros((4,2,len(threshold)));bands=np.zeros((4,2,4));e_count=np.zeros((4,2))
    for k,(lo,hi) in enumerate(bounds):
        ev=(st>=lo)&(st<hi);pairs=(left>=lo)&(right<hi)
        for a in (0,1):
            select=ev&(area[u]==a);count[k,a]=w[tr[select]].sum();e_count[k,a]=w[tr[select&~inhibitory[u]]].sum()
            select=pairs&(ga==a);g=gap[select];ww=gw[select];den[k,a]=ww.sum()
            num[k,a]=[ww[g<t].sum() for t in threshold]
            bands[k,a]=[ww[(g>=lo)&(g<hi)].sum() for lo,hi in zip(edges[:-1],edges[1:])]
    n=np.bincount(area,minlength=2);ne=np.bincount(area[~inhibitory],minlength=2)
    if np.any(ne<=0):raise ValueError('Observed synthetic E cells required in each area')
    result=_finish(count,den,num,bands,n)
    result.update(e_spike_count=e_count,e_rate_hz=e_count/(np.diff(WINDOWS_S,axis=1)*ne[None,:]),
        n_observed_e_by_area=ne,pre_e_rates_hz=e_count[0]/.25/ne,
        pre_isi10_fraction=result['isi_probability'][0,:,PRIMARY_THRESHOLD_INDEX].copy(),
        pre_isi10_density=result['isi_density'][0,:,PRIMARY_THRESHOLD_INDEX].copy())
    result.update(pre_isi10_numerator=num[0,:,PRIMARY_THRESHOLD_INDEX].copy(),pre_isi_denominator=den[0].copy(),
        pre_isi10_probability=result['pre_isi10_fraction'].copy(),observed_e_pre_rates_hz=result['pre_e_rates_hz'].copy(),
        fastburst_valid=bool(np.isfinite(result['isi_probability']).all()))
    return result


@lru_cache(maxsize=8)
def _real_counts(names,source_rows,sources):
    rows=np.asarray(source_rows,int);n=len(rows);count=np.zeros((n,4,2));den=np.zeros((n,4,2));num=np.zeros((n,4,2,len(THRESHOLDS_S)));bands=np.zeros((n,4,2,4))
    bounds=np.rint(WINDOWS_S*30000).astype(np.int64);threshold=np.rint(THRESHOLDS_S*30000).astype(np.int64);edges=np.rint(BAND_EDGES_S*30000).astype(np.int64);sizes=[]
    for a,name in enumerate(names):
        session=load(name)
        if session['sha256']!=dict(sources)[name]:raise AssertionError('Raw MAT source changed')
        sizes.append(len(session['labels']))
        for ri,source in enumerate(rows):
            anchor=session['ev'][118][source]
            for events in session['spikes'][source]:
                clock=(events-anchor)*30000;tick=np.rint(clock).astype(np.int64)
                if np.max(abs(clock-tick),initial=0)>1e-4:raise ValueError('Expected 30kHz recording clock')
                for k,(lo,hi) in enumerate(bounds):
                    selected=tick[(tick>=lo)&(tick<hi)];g=np.diff(selected)
                    if np.any(g<0):raise ValueError('Recorded spikes must be time-ordered')
                    count[ri,k,a]+=len(selected);den[ri,k,a]+=len(g)
                    num[ri,k,a]+=[np.count_nonzero(g<t) for t in threshold]
                    bands[ri,k,a]+=[np.count_nonzero((g>=lo)&(g<hi)) for lo,hi in zip(edges[:-1],edges[1:])]
    return count,den,num,bands,np.asarray(sizes)


def real_reference(names,design,mask):
    """Build only the selected REAL rows; no evaluation-based parameter fitting."""
    names=tuple(names);mask=np.asarray(mask,bool)
    if mask.shape!=(len(design['group']),) or not mask.any():raise ValueError('Nonempty recording-row mask required')
    count,den,num,bands,n=_real_counts(names,tuple(map(int,design['source_rows'])),tuple(sorted(design['sources'].items())))
    w=balanced_weights(design['condition'][mask],design['group'][mask],design['weights'][mask])
    result=_finish(np.einsum('r,rka->ka',w,count[mask]),np.einsum('r,rka->ka',w,den[mask]),
        np.einsum('r,rkat->kat',w,num[mask]),np.einsum('r,rkat->kat',w,bands[mask]),n)
    result.update(pre_isi10_fraction=result['isi_probability'][0,:,PRIMARY_THRESHOLD_INDEX].copy(),
        pre_isi10_density=result['isi_density'][0,:,PRIMARY_THRESHOLD_INDEX].copy(),
        real_source_rows=np.asarray(design['source_rows'])[mask].copy(),sources=dict(design['sources']))
    result.update(pre_isi10_numerator=result['short_interval_count'][0,:,PRIMARY_THRESHOLD_INDEX].copy(),
        pre_isi_denominator=result['interval_count'][0].copy(),pre_isi10_probability=result['pre_isi10_fraction'].copy(),
        fastburst_valid=bool(np.isfinite(result['isi_probability']).all()))
    return result


def summarize(sim_reports,reference):
    """Score absolute errors inside each graph and area before averaging."""
    if not sim_reports:raise ValueError('At least one simulated graph required')
    probability=np.asarray([r['isi_probability'] for r in sim_reports]);actual=reference['isi_probability']
    density=np.asarray([r['isi_density'] for r in sim_reports]);rates=np.asarray([r['rate_hz'] for r in sim_reports])
    primary=np.mean(abs(probability[:,0,:,PRIMARY_THRESHOLD_INDEX]-actual[0,:,PRIMARY_THRESHOLD_INDEX]),axis=1)
    density_error=np.mean(abs(density[:,0,:,PRIMARY_THRESHOLD_INDEX]-reference['isi_density'][0,:,PRIMARY_THRESHOLD_INDEX]),axis=1)
    valid=bool(np.isfinite(probability).all() and np.isfinite(actual).all() and np.isfinite(density).all())
    return dict(pre_isi10_mae=float(primary.mean()),graph_pre_isi10_mae=primary,
        pre_isi10_density_mae=float(density_error.mean()),graph_pre_isi10_density_mae=density_error,
        fastburst_valid=valid,direct_timing_valid=valid,
        observed_e_pre_rates_hz=np.asarray([r['observed_e_pre_rates_hz'] for r in sim_reports]),
        graph_isi_probability=probability,graph_isi_density=density,graph_rate_hz=rates,
        graph_e_rate_hz=np.asarray([r['e_rate_hz'] for r in sim_reports]),
        graph_interval_count=np.asarray([r['interval_count'] for r in sim_reports]),
        graph_short_interval_count=np.asarray([r['short_interval_count'] for r in sim_reports]),
        graph_band_probability=np.asarray([r['band_probability'] for r in sim_reports]),
        graph_band_density=np.asarray([r['band_density'] for r in sim_reports]))
