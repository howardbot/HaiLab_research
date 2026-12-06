"""Pure two-area conductance LIF mechanism prototype, with no empirical spike input.

This illustrative circuit is not fitted to recordings. The pilot borrows only
four observation-count configurations (9/6,10/13,8/13,7/10); synthetic neuron IDs,
E/I assignments, connections and physical parameters are model assumptions.
"""
import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/simulation_network/mechanistic_lif'


@dataclass(frozen=True)
class Parameters:
    dt_s: float=.0001
    start_s: float=-.25
    end_s: float=1.25
    capacitance_pf: float=200.
    leak_ns: float=10.
    rest_mv: float=-65.
    threshold_mv: float=-50.
    reset_mv: float=-65.
    initial_voltage_mv: float=-65.
    exc_reversal_mv: float=0.
    inh_reversal_mv: float=-80.
    refractory_s: float=.002
    exc_tau_s: float=.005
    inh_tau_s: float=.010
    inhibitory_fraction: float=.25
    local_probability: float=.35
    cross_probability: float=.30
    local_exc_ns: float=.8
    local_inh_ns: float=3.2
    cross_exc_ns: float=.6
    local_delay_s: float=.002
    feedforward_delay_s: float=.006
    feedback_delay_s: float=.010
    baseline_current_pa: float=165.
    visual_current_pa: float=100.
    noise_sd_pa: float=20.
    noise_tau_s: float=.020
    shared_fraction: float=.35
    record_every_n: int=5
    seed: int=20261112


# Local E/I recurrence exists in every family. Shared means external input,
# not synaptic cross-area coupling. Direction flags refer to area0=CIP,1=V3A.
FAMILIES={
    'local_only':dict(shared=False,feedforward=False,feedback=False),
    'shared_only':dict(shared=True,feedforward=False,feedback=False),
    'feedforward':dict(shared=False,feedforward=True,feedback=False),
    'feedback':dict(shared=False,feedforward=False,feedback=True),
    'reciprocal':dict(shared=False,feedforward=True,feedback=True),
    'reciprocal_shared':dict(shared=True,feedforward=True,feedback=True),
}
PILOT_FAMILIES=('local_only','shared_only','feedforward','reciprocal')
PILOT_COUNTS=((9,6),(10,13),(8,13),(7,10))


def validate(p):
    if p.dt_s<=0 or p.end_s<=p.start_s or p.capacitance_pf<=0 or p.leak_ns<=0:
        raise ValueError('Positive dt, duration, capacitance and leak are required')
    if p.threshold_mv<=p.reset_mv or p.refractory_s<0 or min(p.exc_tau_s,p.inh_tau_s,p.noise_tau_s)<=0:
        raise ValueError('Invalid threshold/reset or time constants')
    if not 0<=p.inhibitory_fraction<=1 or not 0<=p.shared_fraction<=1:
        raise ValueError('Fractions must lie in[0,1]')
    if not 0<=p.local_probability<=1 or not 0<=p.cross_probability<=1:
        raise ValueError('Connection probabilities must lie in[0,1]')
    if min(p.local_exc_ns,p.local_inh_ns,p.cross_exc_ns,p.noise_sd_pa)<0 or p.record_every_n<1:
        raise ValueError('Conductance magnitudes/noise must be nonnegative')
    for delay in (p.local_delay_s,p.feedforward_delay_s,p.feedback_delay_s):
        if delay<p.dt_s or not np.isclose(delay/p.dt_s,round(delay/p.dt_s),atol=1e-10,rtol=0):
            raise ValueError('All delays must be positive integer multiples of dt')
    if not np.isclose((p.end_s-p.start_s)/p.dt_s,round((p.end_s-p.start_s)/p.dt_s),atol=1e-8,rtol=0):
        raise ValueError('Duration must be an integer multiple of dt')


def voltage_step(voltage_mv,g_exc_ns,g_inh_ns,current_pa,p):
    """Exact voltage solution for conductances/current held constant over one dt.

    nS*mV=pA; pF*mV/ms=pA, so nS*dt_ms/pF is dimensionless.
    The simulator separately decays conductances between these short steps.
    """
    total=p.leak_ns+np.asarray(g_exc_ns)+np.asarray(g_inh_ns)
    equilibrium=(p.leak_ns*p.rest_mv+np.asarray(g_exc_ns)*p.exc_reversal_mv
                 +np.asarray(g_inh_ns)*p.inh_reversal_mv+np.asarray(current_pa))/total
    return equilibrium+(np.asarray(voltage_mv)-equilibrium)*np.exp(-total*(p.dt_s*1000.)/p.capacitance_pf)


def build_network(n_cip,n_v3a,p,seed=None,observed_counts=None):
    """Synthetic Dale-constrained graph, target x source, weights in positive nS.

    Network size and observation size are distinct. Default observes every
    simulated neuron; larger networks retain a seed-fixed random readout subset.
    E/I types never claim to identify a recorded neuron's actual cell class.
    """
    validate(p)
    sizes=np.array([n_cip,n_v3a],int)
    observed=sizes.copy() if observed_counts is None else np.asarray(observed_counts,int)
    if np.any(sizes<1) or observed.shape!=(2,) or np.any(observed<1) or np.any(observed>sizes):
        raise ValueError('Need positive network sizes and readouts no larger than each area')
    graph_seed=int(p.seed+100000 if seed is None else seed)
    rng=np.random.default_rng(graph_seed)
    # Observation count must not change the latent graph or E/I assignments.
    readout_rng=np.random.default_rng(graph_seed+9000001)
    area=np.repeat(np.arange(2),sizes);nunit=len(area)
    inhibitory=np.zeros(nunit,bool);readout=[]
    for a in (0,1):
        units=np.flatnonzero(area==a);n_inh=int(np.floor(len(units)*p.inhibitory_fraction+.5))
        inhibitory[rng.permutation(units)[:n_inh]]=True
        readout.extend(np.sort(readout_rng.choice(units,observed[a],replace=False)))
    local=(rng.random((nunit,nunit))<p.local_probability)&(area[:,None]==area[None,:])
    np.fill_diagonal(local,False)
    cross=(rng.random((nunit,nunit))<p.cross_probability)&(area[:,None]!=area[None,:])
    cross[:,inhibitory]=False
    weights_exc=np.zeros((3,nunit,nunit));weights_inh=np.zeros_like(weights_exc)
    weights_exc[0]=local*(~inhibitory)[None,:]*p.local_exc_ns
    weights_inh[0]=local*inhibitory[None,:]*p.local_inh_ns
    weights_exc[1]=cross*(area[:,None]==0)*(area[None,:]==1)*p.cross_exc_ns
    weights_exc[2]=cross*(area[:,None]==1)*(area[None,:]==0)*p.cross_exc_ns
    readout=np.asarray(readout,int);mask=np.zeros(nunit,bool);mask[readout]=True
    return dict(area=area,inhibitory=inhibitory,weights_exc_ns=weights_exc,weights_inh_ns=weights_inh,
                readout_indices=readout,readout_mask=mask,observed_counts=observed,network_sizes=sizes,
                labels=np.array([f'{("CIP","V3A")[a]}_sim{j:03d}' for a in (0,1) for j in range(sizes[a])]),
                baseline_current_pa=np.full(nunit,p.baseline_current_pa),
                visual_current_pa=np.full(nunit,p.visual_current_pa),
                graph_seed=graph_seed)


def active_weights(network,family):
    flags=FAMILIES[family]
    exc=network['weights_exc_ns'].copy();inh=network['weights_inh_ns'].copy()
    if not flags['feedforward']:exc[1]=0.;inh[1]=0.
    if not flags['feedback']:exc[2]=0.;inh[2]=0.
    return exc,inh


def pulse_envelope(times,pulses):
    """Known rectangular current protocol; no empirical neural response kernel."""
    signal=np.zeros_like(np.asarray(times),dtype=float)
    for onset,duration in pulses:
        if duration<=0:raise ValueError('Pulse duration must be positive')
        signal+=((times>=onset)&(times<onset+duration)).astype(float)
    return signal


def simulate(network,p,family='local_only',pulses=((0.,.15),),n_trials=24,seed=None):
    """Autonomous conductance LIF; threshold spikes are stamped at step END.

    State at t_k is integrated to t_(k+1), then threshold/reset is applied.
    A spike at endpoint index k+1 arrives at a target step START k+1+d.
    Thus the physical arrival is exactly spike_time+delay. All targets integrate
    simultaneously; no event emitted during a step enters another cell that step.
    Refractory cells hold reset voltage, while conductances continue evolving.
    Only trial0 voltage/conductance/input traces are saved; all trials' spikes are.
    """
    validate(p)
    if family not in FAMILIES or n_trials<1:raise ValueError('Unknown family or invalid trial count')
    nunit=len(network['area']);rng=np.random.default_rng(p.seed if seed is None else seed)
    nsteps=round((p.end_s-p.start_s)/p.dt_s)
    steps=np.arange(nsteps);times=p.start_s+steps*p.dt_s
    envelope=pulse_envelope(times,pulses)
    exc_weights,inh_weights=active_weights(network,family)
    if exc_weights.shape!=(3,nunit,nunit) or inh_weights.shape!=exc_weights.shape:
        raise ValueError('Expected three target x source conductance matrices')
    if np.any(exc_weights<0) or np.any(inh_weights<0):raise ValueError('Conductance weights are positive magnitudes')
    inhibitory=network['inhibitory']
    if np.any(exc_weights[:,:,inhibitory]) or np.any(inh_weights[:,:,~inhibitory]):
        raise ValueError('Dale source-type constraint violated')
    if np.any(inh_weights[1:]):raise ValueError('Cross-area projections are excitatory only')
    delays=np.rint(np.array([p.local_delay_s,p.feedforward_delay_s,p.feedback_delay_s])/p.dt_s).astype(int)
    ring_size=int(delays.max())+2
    emitted=np.zeros((ring_size,n_trials,nunit),bool)
    voltage=np.full((n_trials,nunit),p.initial_voltage_mv,dtype=float)
    ge=np.zeros_like(voltage);gi=np.zeros_like(voltage)
    ref_until=np.full((n_trials,nunit),-1,dtype=int)
    ref_steps=int(np.ceil(p.refractory_s/p.dt_s-1e-12))
    # Marginal OU variance remains fixed when shared input is introduced.
    private=rng.normal(size=voltage.shape);common=rng.normal(size=(n_trials,1))
    noise_rho=np.exp(-p.dt_s/p.noise_tau_s);noise_innovation=np.sqrt(1.-noise_rho**2)
    shared_fraction=p.shared_fraction if FAMILIES[family]['shared'] else 0.
    ge_decay=np.exp(-p.dt_s/p.exc_tau_s);gi_decay=np.exp(-p.dt_s/p.inh_tau_s)
    spike_trial=[];spike_unit=[];spike_step=[];spike_pre_reset=[]
    trace_time=[];trace_v=[];trace_ge=[];trace_gi=[];trace_current=[];trace_visual=[];trace_private=[];trace_common=[]
    for k,time in enumerate(times):
        for channel,delay in enumerate(delays):
            source=emitted[(k-delay)%ring_size]
            if np.any(exc_weights[channel]):ge+=source@exc_weights[channel].T
            if np.any(inh_weights[channel]):gi+=source@inh_weights[channel].T
        private=noise_rho*private+noise_innovation*rng.normal(size=private.shape)
        common=noise_rho*common+noise_innovation*rng.normal(size=common.shape)
        independent_current=p.noise_sd_pa*np.sqrt(1.-shared_fraction)*private
        common_current=np.broadcast_to(p.noise_sd_pa*np.sqrt(shared_fraction)*common,voltage.shape)
        visual=np.asarray(network['visual_current_pa'])*envelope[k]
        current=np.asarray(network['baseline_current_pa'])+visual+independent_current+common_current
        if k%p.record_every_n==0:
            trace_time.append(time);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
            trace_current.append(current[0].copy());trace_visual.append(visual.copy());trace_private.append(independent_current[0].copy());trace_common.append(common_current[0].copy())
        candidate=voltage_step(voltage,ge,gi,current,p)
        held=k<ref_until
        candidate[held]=p.reset_mv
        fired=(candidate>=p.threshold_mv)&~held
        if np.any(fired):
            tr,un=np.nonzero(fired);spike_trial.append(tr.astype(np.int32));spike_unit.append(un.astype(np.int16))
            spike_step.append(np.full(len(tr),k+1,dtype=np.int32));spike_pre_reset.append(candidate[fired].copy())
        candidate[fired]=p.reset_mv;ref_until[fired]=k+1+ref_steps
        voltage=candidate
        emitted[(k+1)%ring_size]=fired
        ge*=ge_decay;gi*=gi_decay
        if not(np.all(np.isfinite(voltage)) and np.all(np.isfinite(ge)) and np.all(np.isfinite(gi))):
            raise FloatingPointError('Nonfinite physical state')
    # Final state closes the trace and supports independent closed-form checks.
    trace_time.append(p.end_s);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
    trace_current.append(current[0].copy());trace_visual.append(visual.copy());trace_private.append(independent_current[0].copy());trace_common.append(common_current[0].copy())
    concatenate=lambda values,dtype:np.concatenate(values).astype(dtype) if values else np.array([],dtype=dtype)
    st=concatenate(spike_step,np.int32)
    return dict(spike_time_s=p.start_s+st*p.dt_s,spike_step=st,
                spike_trial=concatenate(spike_trial,np.int32),spike_unit=concatenate(spike_unit,np.int16),
                spike_pre_reset_mv=concatenate(spike_pre_reset,float),trace_times_s=np.asarray(trace_time),
                voltage_trace_mv=np.asarray(trace_v,dtype=np.float32),g_exc_trace_ns=np.asarray(trace_ge,dtype=np.float32),
                g_inh_trace_ns=np.asarray(trace_gi,dtype=np.float32),current_trace_pa=np.asarray(trace_current,dtype=np.float32),
                visual_current_trace_pa=np.asarray(trace_visual,dtype=np.float32),private_current_trace_pa=np.asarray(trace_private,dtype=np.float32),
                common_current_trace_pa=np.asarray(trace_common,dtype=np.float32),final_voltage_mv=voltage,
                final_g_exc_ns=ge,final_g_inh_ns=gi,active_weights_exc_ns=exc_weights,active_weights_inh_ns=inh_weights,
                n_trials=np.asarray(n_trials),simulation_seed=np.asarray(p.seed if seed is None else seed))


def checks():
    from dataclasses import replace
    p=Parameters(dt_s=.001,start_s=0.,end_s=.02,local_delay_s=.001,feedforward_delay_s=.002,feedback_delay_s=.003,
                 baseline_current_pa=0.,visual_current_pa=0.,noise_sd_pa=0.,record_every_n=1)
    expected=p.rest_mv+100./p.leak_ns+(p.reset_mv-p.rest_mv-100./p.leak_ns)*np.exp(-p.leak_ns*p.dt_s*1000/p.capacitance_pf)
    np.testing.assert_allclose(voltage_step(p.reset_mv,0.,0.,100.,p),expected,rtol=0,atol=1e-13)
    assert voltage_step(-60.,2.,0.,0.,p)>voltage_step(-60.,0.,0.,0.,p)
    assert voltage_step(-60.,0.,2.,0.,p)<voltage_step(-60.,0.,0.,0.,p)
    network=build_network(4,4,p,seed=19)
    assert not np.any(network['weights_exc_ns'][:,:,network['inhibitory']])
    assert not np.any(network['weights_inh_ns'][:,:,~network['inhibitory']])
    quiet=simulate(network,p,n_trials=2,seed=17)
    assert len(quiet['spike_time_s'])==0
    np.testing.assert_allclose(quiet['voltage_trace_mv'],p.rest_mv)
    np.testing.assert_array_equal(quiet['final_voltage_mv'][0],quiet['final_voltage_mv'][1])
    driven=build_network(4,4,replace(p,baseline_current_pa=1000.),seed=19)
    a=simulate(driven,p,n_trials=2,seed=17)
    b=simulate(driven,p,n_trials=2,seed=17)
    assert len(a['spike_time_s'])>0
    np.testing.assert_array_equal(a['spike_step'],b['spike_step'])


def write_csv(path,rows):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def summarize(result,network,p,pulses,pair_name,family,seed,schedule_name):
    rows=[]
    intervals=((p.start_s,0.,'baseline'),(0.,min(p.end_s,1.2),'response'))
    for a,name in enumerate(('CIP','V3A')):
        readout=network['readout_indices'][network['area'][network['readout_indices']]==a]
        neurons=np.flatnonzero(network['area']==a)
        for lo,hi,label in intervals:
            choose=(result['spike_time_s']>=lo)&(result['spike_time_s']<hi)&np.isin(result['spike_unit'],readout)
            rows.append(dict(pair=pair_name,area=name,family=family,schedule=schedule_name,pulse_count=len(pulses),pulse_width_s=pulses[0][1],
                             total_on_time_s=sum(duration for onset,duration in pulses),window=label,n_trials=int(result['n_trials']),
                             n_network=int(len(neurons)),n_readout=int(len(readout)),n_inhibitory=int(network['inhibitory'][neurons].sum()),
                             n_hidden=int(len(neurons)-len(readout)),readout_spikes=int(choose.sum()),
                             readout_rate_hz=float(choose.sum()/(int(result['n_trials'])*len(readout)*(hi-lo))),
                             simulation_seed=seed,graph_seed=int(network['graph_seed'])))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--families',nargs='+',choices=tuple(FAMILIES),default=list(PILOT_FAMILIES))
    parser.add_argument('--pulse-counts',nargs='+',type=int,choices=(1,2,4),default=[1,2,4])
    parser.add_argument('--trials',type=int,default=24)
    parser.add_argument('--network-size',nargs=2,type=int,metavar=('CIP','V3A'))
    parser.add_argument('--seed',type=int,default=20261112)
    args=parser.parse_args();checks()
    p=Parameters(seed=args.seed);validate(p)
    source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    summary=[];files=[];network_rows=[]
    for pair_index,observed in enumerate(PILOT_COUNTS):
        sizes=observed if args.network_size is None else tuple(args.network_size)
        network=build_network(*sizes,p,seed=p.seed+100000+100*pair_index,observed_counts=observed)
        pair_name=f'pilot{pair_index+1}_readout{observed[0]}_{observed[1]}'
        simulation_seed=p.seed+100*pair_index
        for a in (0,1):
            units=network['area']==a
            network_rows.append(dict(pair=pair_name,area=('CIP','V3A')[a],network_count=int(units.sum()),readout_count=observed[a],
                                     n_exc=int((~network['inhibitory'][units]).sum()),n_inh=int(network['inhibitory'][units].sum()),
                                     n_hidden=int(units.sum()-observed[a]),graph_seed=int(network['graph_seed'])))
        schedules=[('single_sustained',((0.,1.017),))]
        schedules.extend((f'{count}short',tuple((.3*j,.15) for j in range(count))) for count in args.pulse_counts)
        for family in args.families:
            for schedule_name,pulses in schedules:
                count=len(pulses)
                result=simulate(network,p,family,pulses,args.trials,simulation_seed)
                filename=f'{pair_name}_{family}_{schedule_name}.npz'
                np.savez_compressed(args.output_dir/filename,**result,
                                    area=network['area'],inhibitory=network['inhibitory'],readout_indices=network['readout_indices'],readout_mask=network['readout_mask'],
                                    network_sizes=network['network_sizes'],observed_counts=network['observed_counts'],labels=network['labels'],
                                    weights_exc_ns=network['weights_exc_ns'],weights_inh_ns=network['weights_inh_ns'],
                                    baseline_current_pa=network['baseline_current_pa'],visual_current_pa=network['visual_current_pa'],
                                    pulses=np.asarray(pulses),pulse_width_s=pulses[0][1],total_on_time_s=sum(duration for onset,duration in pulses),schedule_name=schedule_name,
                                    family=family,pair=pair_name,parameters_json=json.dumps(asdict(p),sort_keys=True),graph_seed=network['graph_seed'],
                                    script_sha256=source_hash)
                files.append(dict(file=filename,sha256=hashlib.sha256((args.output_dir/filename).read_bytes()).hexdigest()))
                summary.extend(summarize(result,network,p,pulses,pair_name,family,simulation_seed,schedule_name))
                print(json.dumps(dict(pair=pair_name,family=family,schedule=schedule_name,pulses=count,spikes=len(result['spike_time_s']))),flush=True)
    write_csv(args.output_dir/'summary.csv',summary);write_csv(args.output_dir/'network_inventory.csv',network_rows)
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=source_hash:raise AssertionError('Simulator source changed during pilot')
    manifest=dict(script_sha256=source_hash,parameters=asdict(p),families_available=FAMILIES,families_run=args.families,pulse_counts=args.pulse_counts,
                  trials=args.trials,files=files,readout_count_configs=PILOT_COUNTS,network_size_override=args.network_size,
                  model='ConductanceLIF: C dV/dt=gL(EL−V)+gE(EE−V)+gI(EI−V)+Iexternal. Exactconstantconductance voltage step; ge/gi exponentialdecay. Thresholdendstep emitsoneevent,voltage reset/hardref; noPoissonspikehazard,GLM,phasecorrection,adaptationorplasticity.',
                  units='Voltage mV; capacitancepF; conductancenS; currentpA; time s inAPI. nS*mV=pA,pF*mV/ms=pA; stepconvertsseconds to milliseconds.',
                  timing='Spike recordedatENDstepindexk+1; synapticarrivals atSTARTindexk+1+delaysteps exactlyspiketime+delay. Simultaneousallunitupdates. Refractoryholdsreset whileconductancesevolve. FirsttrialtraceatstepSTARTafterarrivals; finaltraceatend. Spikepre_reset_mv proves thresholdcrossing.',
                  external='No neuraldataread. Perneuronsamefixedbaseline165pA,knownrectangularvisualcurrent100pA. TotalmarginalOUσ20pA/τ20ms inallfamilies;sharedinputfamilies sqrt(1−f)*privateunitOU+sqrt(f)*commontrialOU,f=.35. Trialstatesreset,OUstationaryindependentbetween trials. Samegraphandrandominputseeds acrossfamilies/schedules.',
                  population='DefaultnetworkN=readoutN foruser-requestedsmallscale. RandomlyassignedNI=floor(.25N+.5) perarea withinTOTALN; noempiricalcelltyping. --network-size supportslargerhiddenvirtualpopulation, observationreadoutfixedseedrandomsubset. SyntheticIDsnotidentifiedrealunits.',
                  connectivity='LocalE/Ipositiveconductancemagnitudes withDalesourceconstraint,diagonalzero. CrossareaprojectionsEsourceonly,targetEorI. Familiesgatecrossdirections/sharedexternalOU; localloopalwayspresent. Connectivitygraphsnotselectedbydatafit.',
                  pulse_protocol='Single_sustained reference pulse0–1.017s, plus knownshortrectangularpulses width150ms,onsets0,.3,.6,.9 asneeded. Shortpulsecounts changeTOTALon time150/300/600ms. Referenceuses1.017s taskduration only,notempiricalneuralresponse. Illustration,notmatchedenergyorSNRexperiment.',
                  status='Runnablemechanismcore/pilotonly. Physicalparameterchoicesareillustrative,nofittingtorealrates/PSTH/counts/ISI,nostructureidentified,norealspikeprefix/trialcount/gains/conditiontemplates. Architecturecanaltermeanactivity; nomatched-rate modelcompetitionyet. Readouts6–13 areobservationcounts,notcompletecorticalcircuit evidence.',
                  output='Sparsealltrialspikes andtrial0voltage,gE/gI,currentcomponents sampled everyrecord_every_n steps. Allweights/types/readout/config/protocol/seedsstored; graphandnoise independentofempirical recordings.')
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='complete',simulations=len(files),output=str(args.output_dir))),flush=True)


if __name__=='__main__':main()
