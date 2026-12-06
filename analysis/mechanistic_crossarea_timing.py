"""Exact observed-population spike timing scores; no neuron correspondence.

Each observed spike is a delta of mass1/N_observed_in_area. Hidden/latent cells
are excluded by explicit readout_indices. Time is relative to recordedEID118;
spikes in[0,.5) are retained and causal-filter tails integrated to infinity.

For tau, K(mu,nu)=sum(w_i*w_j*exp(-abs(t_i-t_j)/tau)). Thus d²=Kxx+Kyy−2Kxy
is2/tau times the squared L2 difference of causal exponential-filtered trains.
It is twice vanRossum2001's squared-distance normalization: one spike versus
empty gives1 here (original gives1/2). No spike binning/output retiming occurs.

Condition/group cells, not duplicate exported rows, are the repeat units. Every
cell is its inverse-multiplicity-weighted Hilbert mean of source rows. Compare
ALL real×sim cells, all distinct real repeat pairs, and all distinct sim repeat
pairs within each condition; then average conditions equally. The signed
RS−.5(RR+SS) is an unbiased conditional-mean-embedding discrepancy when repeats
are independent with a common conditional mean (e.g.exchangeable repeats), and
is retained when negative. Independent but group-drifting means do not suffice;
with export-group drift this is a descriptive signed U-statistic. It measures mean intensity;
it is NOT a test of cross-area dependency or single-trial distribution equality.
The direct-sum'joint' score is the average two marginal squared distances and
also does NOT identify cross-area covariance. Count-only and normalized-shape
scores are separate diagnostics, not an additive decomposition of raw d².

PRIMARY methods:
vanRossum2001,NeuralComput13:751–763,doi10.1162/089976601300014321
https://www.pure.ed.ac.uk/ws/portalfiles/portal/7772755/089976601300014321.pdf
Victor&Purpura1996,JNeurophysiol76:1310–1326,doi10.1152/jn.1996.76.2.1310
https://journals.physiology.org/doi/10.1152/jn.1996.76.2.1310
Victor&Purpura1997,Network8:127–164,doi10.1088/0954-898X/8/2/003
https://www.tandfonline.com/doi/abs/10.1088/0954-898X_8_2_003
Victor–Purpura insertion/deletion/movement costs motivate separating count and
timing sensitivity, but that edit metric is not claimed/implemented here.
"""
from dataclasses import dataclass
from itertools import combinations,product
import numpy as np

TAUS_S=np.array([.002,.005,.010,.020])
WINDOW_S=(0.,.5)
AREA_NAMES=('CIP','V3A')


@dataclass(frozen=True)
class SpikeMeasure:
    times_s: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        times=np.asarray(self.times_s,dtype=float);weights=np.asarray(self.weights,dtype=float)
        if times.ndim!=1 or weights.shape!=times.shape or not np.isfinite(times).all() or not np.isfinite(weights).all() or np.any(weights<0):
            raise ValueError('Finite one-dimensional spike times and nonnegative weights required')
        order=np.argsort(times,kind='stable')
        times=times[order].copy();weights=weights[order].copy();times.setflags(write=False);weights.setflags(write=False)
        object.__setattr__(self,'times_s',times);object.__setattr__(self,'weights',weights)

    @property
    def mass(self):return float(self.weights.sum())


def population_measures_from_events(spike_times_s,spike_trial,spike_unit,n_trials,unit_area,
                                    readout_indices=None,expected_observed_counts=None,window_s=WINDOW_S):
    """Return rows×2 measures; variable latent N, fixed explicit observed readout.

    unit_area describes ALL simulated units; events retain original unit indices.
    readout_indices must contain unique network unit indices. Its order creates
    no real/synthetic identity pairing; area pooling is permutation invariant.
    """
    t=np.asarray(spike_times_s,float);tr=np.asarray(spike_trial);un=np.asarray(spike_unit);area=np.asarray(unit_area)
    if t.ndim!=1 or tr.shape!=t.shape or un.shape!=t.shape or not np.isfinite(t).all():raise ValueError('Invalid event arrays')
    if n_trials<1 or int(n_trials)!=n_trials or area.ndim!=1 or np.any(area<0) or np.any(area!=area.astype(int)):
        raise ValueError('Invalid trial/area design')
    if np.any(tr!=tr.astype(int)) or np.any(un!=un.astype(int)) or np.any(tr<0) or np.any(tr>=n_trials) or np.any(un<0) or np.any(un>=len(area)):
        raise ValueError('Event trial/unit index out of bounds')
    tr=tr.astype(int);un=un.astype(int)
    obs=np.arange(len(area)) if readout_indices is None else np.asarray(readout_indices)
    if obs.ndim!=1 or np.any(obs!=obs.astype(int)) or len(np.unique(obs))!=len(obs) or np.any(obs<0) or np.any(obs>=len(area)):
        raise ValueError('Observed readout indices must be unique valid unit indices')
    obs=obs.astype(int);counts=tuple(int(sum(area[obs]==a)) for a in (0,1))
    if not np.all(np.isin(area[obs],(0,1))) or min(counts)<1 or (expected_observed_counts is not None and counts!=tuple(expected_observed_counts)):
        raise ValueError('Observed area counts do not match the fixed requested readout')
    left,right=map(float,window_s)
    if not(np.isfinite(left) and np.isfinite(right) and left<right):raise ValueError('Invalid half-open scoring window')
    observed=np.zeros(len(area),bool);observed[obs]=True;keep=observed[un]&(t>=left)&(t<right)
    # Group once rather than rescanning every hidden/observed event576times.
    keys=tr[keep]*2+area[un[keep]].astype(int);order=np.argsort(keys,kind='stable')
    times=t[keep][order];boundaries=np.r_[0,np.cumsum(np.bincount(keys,minlength=2*int(n_trials)))]
    answer=[]
    for row in range(int(n_trials)):
        answer.append(tuple(SpikeMeasure(times[boundaries[2*row+a]:boundaries[2*row+a+1]],
            np.full(boundaries[2*row+a+1]-boundaries[2*row+a],1./counts[a])) for a in (0,1)))
    return answer


def real_population_events(names,design=None,window_s=WINDOW_S):
    """Load raw MAT30kHz events, not cached5ms counts; preserve source-row design."""
    import simulation_spike_forecast as coarse
    from paired_area_followup import load
    design=coarse.paired_counts(names) if design is None else design
    rows=np.asarray(design['source_rows'],int);all_time=[];all_trial=[];all_unit=[];offset=0;max_error=0.
    for name in names:
        session=load(name)
        if session['sha256']!=design['sources'][name]:raise AssertionError('Recording hash differs from frozen design')
        onset=session['ev'][118][rows]
        if np.any(onset+window_s[0]<session['ev'][111][rows]-1e-9) or np.any(onset+window_s[1]>session['ev'][112][rows]+1e-9):
            raise ValueError('Raw recording does not cover complete score window')
        for row,source in enumerate(rows):
            for unit,times in enumerate(session['spikes'][source]):
                raw=(times-onset[row])*30000.;ticks=np.rint(raw).astype(np.int64)
                max_error=max(max_error,float(np.max(abs(raw-ticks),initial=0.)))
                relative=ticks/30000.;take=(relative>=window_s[0])&(relative<window_s[1])
                all_time.extend(relative[take]);all_trial.extend([row]*int(take.sum()));all_unit.extend([offset+unit]*int(take.sum()))
        offset+=len(session['labels'])
    if max_error>1e-4:raise ValueError('Expected raw30kHz timestamps; no rounding a coarser export')
    area=np.asarray(design['area']);observed_counts=tuple(int(sum(area==a)) for a in (0,1))
    measures=population_measures_from_events(all_time,all_trial,all_unit,len(rows),area,
        expected_observed_counts=observed_counts,window_s=window_s)
    return dict(measures=measures,condition=np.asarray(design['condition']),group=np.asarray(design['group']),
        weights=np.asarray(design['weights']),source_rows=rows,observed_counts=observed_counts,
        sources=dict(design['sources']),max_tick_error=max_error,window_s=tuple(window_s),
        raw_spike_events=len(all_time),anchor='EID118; physical display timing remains unverified')


def merge_measures(measures,weights):
    w=np.asarray(weights,float)
    if w.shape!=(len(measures),) or np.any(w<=0) or not np.isfinite(w).all():raise ValueError('Positive finite row weights required')
    w=w/w.sum()
    return SpikeMeasure(np.concatenate([m.times_s for m in measures]),np.concatenate([m.weights*q for m,q in zip(measures,w)]))


def subset_recordings(recordings,mask):
    """Restrict raw reference rows before preparing a TRAIN-only cache."""
    mask=np.asarray(mask,bool)
    if mask.shape!=(len(recordings['measures']),):raise ValueError('Reference mask length differs')
    answer=dict(recordings)
    answer['measures']=[value for value,take in zip(recordings['measures'],mask) if take]
    for key in ('condition','group','weights','source_rows'):answer[key]=recordings[key][mask]
    return answer


def collapse_cells(measures,condition,groups,weights=None):
    """Collapse duplicate exported condition/group rows in the linear feature space."""
    n=len(measures);c=np.asarray(condition);g=np.asarray(groups);w=np.ones(n) if weights is None else np.asarray(weights,float)
    if c.shape!=(n,) or g.shape!=(n,) or w.shape!=(n,) or np.any(w<=0) or not np.isfinite(w).all():raise ValueError('Invalid repeated-cell design')
    if any(len(row)!=2 for row in measures):raise ValueError('Exactly two observed-area measures required')
    cells=[];metadata=[]
    for cond in np.unique(c):
        for group in np.unique(g[c==cond]):
            take=np.flatnonzero((c==cond)&(g==group))
            cells.append(tuple(merge_measures([measures[index][a] for index in take],w[take]) for a in (0,1)))
            metadata.append(dict(condition=int(cond),group=int(group),raw_rows=len(take),input_weight=float(w[take].sum())))
    return cells,metadata


def measure_inner(left,right,taus_s=TAUS_S):
    """Exact exponential-kernel sum, vectorized prefix/suffix evaluation."""
    taus=np.asarray(taus_s,float)
    if taus.ndim!=1 or np.any(taus<=0) or not np.isfinite(taus).all():raise ValueError('Positive finite time constants required')
    if not len(left.times_s) or not len(right.times_s):return np.zeros(len(taus))
    span=max(left.times_s[-1],right.times_s[-1])-min(left.times_s[0],right.times_s[0]);answer=[]
    for tau in taus:
        if span/tau>600:
            # Overflow-safe fallback; it still integrates the exact kernel and
            # never bins the event times or truncates the exponential tail.
            value=0.
            for start in range(0,len(left.times_s),128):
                delta=abs(left.times_s[start:start+128,None]-right.times_s[None,:])
                value+=float(left.weights[start:start+128]@(np.exp(-delta/tau)@right.weights))
        else:
            center=(min(left.times_s[0],right.times_s[0])+max(left.times_s[-1],right.times_s[-1]))/2.
            ep=np.exp((right.times_s-center)/tau)
            prefix=np.r_[0.,np.cumsum(right.weights*ep)]
            suffix=np.r_[np.cumsum((right.weights/ep)[::-1])[::-1],0.]
            j=np.searchsorted(right.times_s,left.times_s,side='right');query=np.exp((left.times_s-center)/tau)
            value=float(left.weights@(prefix[j]/query+suffix[j]*query))
        answer.append(value)
    return np.asarray(answer)


def squared_distance(left,right,taus_s=TAUS_S,normalize_mass=False):
    if normalize_mass:
        if left.mass<=0 or right.mass<=0:return np.full(len(taus_s),np.nan)
        left=SpikeMeasure(left.times_s,left.weights/left.mass);right=SpikeMeasure(right.times_s,right.weights/right.mass)
    values=measure_inner(left,left,taus_s)+measure_inner(right,right,taus_s)-2.*measure_inner(left,right,taus_s)
    if np.any(values < -1e-9):raise FloatingPointError('Negative squared Hilbert distance')
    return np.maximum(values,0.)


def _pair_statistics(cells,pairs,taus,areas):
    raw=[];shape=[];count=[]
    for i,j in pairs:
        raw.append(np.mean([squared_distance(cells[i][a],cells[j][a],taus) for a in areas],axis=0))
        count.append(float(np.mean([(cells[i][a].mass-cells[j][a].mass)**2 for a in areas])))
        if all(cells[index][a].mass>0 for index in (i,j) for a in areas):
            shape.append(np.mean([squared_distance(cells[i][a],cells[j][a],taus,True) for a in areas],axis=0))
    if not raw:raise ValueError('At least two distinct repeat cells required in each population')
    return dict(raw=np.mean(raw,axis=0),count=float(np.mean(count)),shape=np.mean(shape,axis=0) if shape else np.full(len(taus),np.nan),
        n_pairs=len(raw),n_shape_pairs=len(shape))


def evaluate_condition_matched(real_measures,sim_measures,real_condition,real_groups,sim_condition,sim_groups,
                               real_weights=None,sim_weights=None,taus_s=TAUS_S,required_conditions=None):
    """Return all per-condition rows plus equal-condition summary rows.

    Model traces must be a fresh independent realization for an interpretable
    predictive comparison; no real/sim trial is paired by proximity. Groups on
    either side need not share labels. Duplicate cells are averaged, not counted
    as extra repeats. Missing conditions or fewer than two repeat cells fail.
    Unbiased mean-discrepancy interpretation additionally assumes repeats share
    a common condition-specific mean; known export-group drift limits that claim.
    """
    taus=np.asarray(taus_s,float)
    rc,rm=collapse_cells(real_measures,real_condition,real_groups,real_weights)
    sc,sm=collapse_cells(sim_measures,sim_condition,sim_groups,sim_weights)
    rconds={row['condition'] for row in rm};sconds={row['condition'] for row in sm}
    required=rconds if required_conditions is None else set(map(int,required_conditions))
    if rconds!=required or sconds!=required:raise ValueError('Real/sim must contain exactly every required known condition')
    rows=[]
    for condition in sorted(required):
        ri=[i for i,row in enumerate(rm) if row['condition']==condition];si=[i for i,row in enumerate(sm) if row['condition']==condition]
        if len(ri)<2 or len(si)<2:raise ValueError('At least two independent repeat cells per condition required')
        cells=[rc[i] for i in ri]+[sc[i] for i in si];nr=len(ri);ns=len(si)
        pairs=dict(real_sim=list(product(range(nr),range(nr,nr+ns))),real_repeat=list(combinations(range(nr),2)),sim_repeat=list(combinations(range(nr,nr+ns),2)))
        for area,areas in [('CIP',(0,)),('V3A',(1,)),('joint_direct_sum',(0,1))]:
            values={key:_pair_statistics(cells,pair,taus,areas) for key,pair in pairs.items()}
            for k,tau in enumerate(taus):
                row=dict(condition=int(condition),area=area,tau_s=float(tau),real_repeat_cells=nr,sim_repeat_cells=ns,
                    real_duplicate_rows_collapsed=sum(rm[i]['raw_rows']-1 for i in ri),sim_duplicate_rows_collapsed=sum(sm[i]['raw_rows']-1 for i in si))
                for label,value in values.items():
                    row[f'{label}_d2']=float(value['raw'][k]);row[f'{label}_count_d2']=value['count']
                    row[f'{label}_shape_d2']=float(value['shape'][k]) if np.isfinite(value['shape'][k]) else None
                    row[f'{label}_pairs']=value['n_pairs'];row[f'{label}_shape_pairs']=value['n_shape_pairs']
                row['signed_mean_discrepancy']=row['real_sim_d2']-.5*(row['real_repeat_d2']+row['sim_repeat_d2'])
                row['signed_count_mean_discrepancy']=row['real_sim_count_d2']-.5*(row['real_repeat_count_d2']+row['sim_repeat_count_d2'])
                row['predictive_excess_vs_real_repeat']=row['real_sim_d2']-row['real_repeat_d2']
                rows.append(row)
    summaries=[]
    for area in ('CIP','V3A','joint_direct_sum'):
        for tau in taus:
            take=[row for row in rows if row['area']==area and row['tau_s']==float(tau)]
            summary=dict(area=area,tau_s=float(tau),conditions=len(take),condition_weighting='equal_all_required_conditions')
            for key in ('real_sim_d2','real_repeat_d2','sim_repeat_d2','real_sim_count_d2','real_repeat_count_d2','sim_repeat_count_d2','signed_mean_discrepancy','signed_count_mean_discrepancy','predictive_excess_vs_real_repeat'):
                summary[key]=float(np.mean([row[key] for row in take]))
            # Shape scores use the identical condition subset for RS/RR/SS;
            # report every exclusion instead of silently taking three nanmeans.
            valid=[row for row in take if all(row[f'{label}_shape_d2'] is not None for label in ('real_sim','real_repeat','sim_repeat'))]
            summary['shape_complete_conditions']=len(valid)
            for label in ('real_sim','real_repeat','sim_repeat'):
                summary[f'{label}_shape_d2']=float(np.mean([row[f'{label}_shape_d2'] for row in valid])) if valid else None
                summary[f'{label}_shape_pairs']=sum(row[f'{label}_shape_pairs'] for row in take)
                summary[f'{label}_pairs']=sum(row[f'{label}_pairs'] for row in take)
            summary['real_sim_to_real_repeat_ratio']=summary['real_sim_d2']/summary['real_repeat_d2'] if summary['real_repeat_d2']>0 else None
            summaries.append(summary)
    return dict(condition_rows=rows,summary_rows=summaries,real_cells=rm,sim_cells=sm,
        normalization='K=exp(-|dt|/tau),spike mass1/Nobserved; squared distance2x originalvanRossum; fulltail; no binning',
        shape_scope='Mass-normalize each nonempty area/group-condition mean measure; empty pairs excluded with coverage; not additive count/shape decomposition',
        scope='Conditionalmean temporal intensity and predictive population spike distance; direct-sum joint is not cross-area dependency validation')


def _prepare_population(measures,condition,groups,weights,taus,required_conditions):
    cells,metadata=collapse_cells(measures,condition,groups,weights)
    conditions={row['condition'] for row in metadata}
    required=conditions if required_conditions is None else set(map(int,required_conditions))
    if conditions!=required:raise ValueError('Every required condition must be present exactly in the population design')
    output={}
    for cond in sorted(required):
        indices=[i for i,row in enumerate(metadata) if row['condition']==cond];n=len(indices)
        if n<2:raise ValueError('At least two distinct repeat cells per condition required')
        areas=[]
        for a in (0,1):
            values=[cells[i][a] for i in indices];mean=merge_measures(values,np.ones(n))
            mean_diagonal=np.mean([measure_inner(value,value,taus) for value in values],axis=0)
            mean_norm=measure_inner(mean,mean,taus)
            off_diagonal=(n*mean_norm-mean_diagonal)/(n-1.)
            masses=np.array([value.mass for value in values]);mean_count=float(masses.mean())
            mean_count_square=float(np.mean(masses**2));off_count=(n*mean_count**2-mean_count_square)/(n-1.)
            areas.append(dict(mean=mean,mean_diagonal=mean_diagonal,off_diagonal=off_diagonal,
                mean_mass=mean_count,mean_mass_square=mean_count_square,off_count_product=off_count))
        output[cond]=dict(areas=areas,n_cells=n,raw_rows=sum(metadata[i]['raw_rows'] for i in indices),
            duplicate_rows_collapsed=sum(metadata[i]['raw_rows']-1 for i in indices))
    return output,metadata


def prepare_reference(measures,condition,groups,weights=None,taus_s=(.005,),required_conditions=None):
    """Cache exact REAL TRAIN mean embeddings/self norms once per pair/fold.

    Supply TRAIN rows only, e.g.subset_recordings(raw,train_mask), never the full
    real recording with a training label. The cache has no fitted temporal
    template used as a generative input; it is solely a scoring reference.
    """
    taus=np.asarray(taus_s,float)
    if taus.ndim!=1 or np.any(taus<=0) or not np.isfinite(taus).all():raise ValueError('Invalid time constants')
    values,metadata=_prepare_population(measures,condition,groups,weights,taus,required_conditions)
    return dict(taus_s=taus,population=values,metadata=metadata,required_conditions=np.array(sorted(values),int),
        normalization='exp(-abs(dt)/tau),spike mass1/Nobserved,squared2xoriginalvanRossum,fulltail',
        scope='TRAIN-only scoring cache; linear mean embedding cannot identify cross-area dependency')


def score_mean_embedding(reference,sim_measures,condition,groups,weights=None):
    """Fast exact all-pairs-equivalent signed TRAIN score via aggregate kernels.

    No pairwise matching/sampling. For nrepeat cells, mean offdiagonal kernel is
    (n*K(mean,mean)−meanK(cell,cell))/(n−1). This preserves negative unbiased
    discrepancies and avoidsO(nrepeats²) event kernels. Primary scalar is the
    equal-area/equal-condition mean at a single requested tau; with multiple
    taus, caller must select the declared timescale from summary_rows explicitly.
    """
    taus=np.asarray(reference['taus_s'])
    sim,metadata=_prepare_population(sim_measures,condition,groups,weights,taus,reference['required_conditions'])
    rows=[]
    for cond,real in reference['population'].items():
        for a,name in enumerate(AREA_NAMES):
            r=real['areas'][a];s=sim[cond]['areas'][a];cross=measure_inner(r['mean'],s['mean'],taus)
            rr=2*(r['mean_diagonal']-r['off_diagonal']);ss=2*(s['mean_diagonal']-s['off_diagonal'])
            rs=r['mean_diagonal']+s['mean_diagonal']-2*cross
            discrepancy=r['off_diagonal']+s['off_diagonal']-2*cross
            count_rr=2*(r['mean_mass_square']-r['off_count_product']);count_ss=2*(s['mean_mass_square']-s['off_count_product'])
            count_rs=r['mean_mass_square']+s['mean_mass_square']-2*r['mean_mass']*s['mean_mass']
            count_delta=r['off_count_product']+s['off_count_product']-2*r['mean_mass']*s['mean_mass']
            for k,tau in enumerate(taus):
                if min(rr[k],ss[k],rs[k]) < -1e-9:raise FloatingPointError('Negative predictive squared distance')
                rows.append(dict(condition=int(cond),area=name,tau_s=float(tau),real_repeat_cells=real['n_cells'],sim_repeat_cells=sim[cond]['n_cells'],
                    real_duplicate_rows_collapsed=real['duplicate_rows_collapsed'],sim_duplicate_rows_collapsed=sim[cond]['duplicate_rows_collapsed'],
                    real_sim_d2=float(max(rs[k],0.)),real_repeat_d2=float(max(rr[k],0.)),sim_repeat_d2=float(max(ss[k],0.)),
                    signed_mean_discrepancy=float(discrepancy[k]),predictive_excess_vs_real_repeat=float(rs[k]-rr[k]),
                    real_sim_count_d2=float(max(count_rs,0.)),real_repeat_count_d2=float(max(count_rr,0.)),sim_repeat_count_d2=float(max(count_ss,0.)),
                    signed_count_mean_discrepancy=float(count_delta)))
    summaries=[]
    for tau in taus:
        for area in (*AREA_NAMES,'joint_direct_sum'):
            take=[row for row in rows if row['tau_s']==float(tau) and (area=='joint_direct_sum' or row['area']==area)]
            summaries.append(dict(area=area,tau_s=float(tau),conditions=len(reference['required_conditions']),
                **{key:float(np.mean([row[key] for row in take])) for key in ('real_sim_d2','real_repeat_d2','sim_repeat_d2',
                'signed_mean_discrepancy','predictive_excess_vs_real_repeat','real_sim_count_d2','real_repeat_count_d2','sim_repeat_count_d2','signed_count_mean_discrepancy')}))
    answer=dict(condition_rows=rows,summary_rows=summaries,sim_cells=metadata,scope=reference['scope'])
    if len(taus)==1:
        answer['score']=next(row['signed_mean_discrepancy'] for row in summaries if row['area']=='joint_direct_sum')
    return answer
