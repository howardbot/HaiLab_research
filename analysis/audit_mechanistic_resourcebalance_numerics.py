"""Independent deterministic input/shape preflight; no network simulations."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

import audit_mechanistic_resourcebalance_model as audit
import mechanistic_resourcebalance_model as model
from mechanistic_lif import Parameters
from mechanistic_lif_combined import Mechanism
from audit_mechanistic_adaptation import close,sha

ROOT=model.weak.ROOT
OUT=ROOT/'results/mechanistic_resourcebalance_audit'


def main():
    reports=[];inputs={}
    for path in sorted((ROOT/'results/simulation_network/mechanistic_weakstate').glob('*_fit.npz')):
        inputs[str(path)]=sha(path)
        with np.load(path,allow_pickle=False) as z:
            p=Parameters(**json.loads(z['parameters_json'].item()))
            m=Mechanism(**json.loads(z['mechanism_json'].item()))
            pulses=tuple(tuple(tuple(v) for v in area) for area in json.loads(z['pulses_by_area_json'].item()))
            taus=z['rise_tau_s']
            for u in (4.,6.,8.,12.):
                independent=audit.independent_balance(p,pulses,m,taus,u)
                actual=model.balance_profiles(p,pulses,m,taus,u)
                for key,expected in (('area_gains',independent['gain_by_area']),('common_gain',independent['common_gain']),
                                     ('reference_integrals_s',independent['reference_integrals_s']),('new_integrals_s',independent['candidate_integrals_s'])):
                    close(actual[key],expected,'independent known-input '+key,atol=1e-12)
                error=0.;analytic_error=0.
                for area in (0,1):
                    profile=independent['profiles'][area]
                    for key in model.PROFILE_KEYS:close(actual['profile'][key][:,area],profile[key],'independent recurrence '+key,atol=2e-13)
                    oracle=audit.continuous_oracle(p,pulses[area],m,float(taus[area]),u)
                    error=max(error,max(float(abs(oracle[key]-profile[key]).max()) for key in ('rise','q_exc','q_inh','recruitment','exc_drive','inh_drive')))
                    if taus[area]==0:
                        first=np.flatnonzero(profile['stimulus'])[0]
                        age=profile['times'][first:]-profile['times'][first]
                        equilibrium=1/(1+u)
                        analytic=equilibrium+(1-equilibrium)*np.exp(-(1+u)*age/m.exc_tau_s)
                        analytic_error=max(analytic_error,float(abs(profile['q_exc'][first:]-analytic).max()))
                assert error<.001 and analytic_error<1e-12
                reports.append(dict(case=path.name,u=u,area_gains=actual['area_gains'].tolist(),common_gain=actual['common_gain'],max_ode_error=error,max_analytic_error=analytic_error))
    assert len(reports)==64
    # Independent shape implementation vs the production helper on deliberately
    # opposed graph errors and distinct suppression/rebound windows.
    area=np.array([0,0,1,1]);real=np.full((2,75,4),.1);real[:,30]=.5
    real[:,35:40]=.05;real[:,40:45]=.15
    generated=np.stack([real.copy(),real.copy()]);generated[0,:,30]=.6;generated[1,:,30]=.4
    generated[0,:,35:]+=.05;generated[1,:,35:]-=.05
    independent=audit.independent_shape(generated,real,area);actual=model.shape_metrics(generated,real,area)
    for key,value in independent.items():close(actual[key],value,'independent shape '+key)
    sources={str(Path(__file__)):sha(__file__),str(Path(audit.__file__)):sha(audit.__file__),str(Path(model.__file__)):sha(model.__file__)}
    result=dict(all_checks_passed=True,cases=16,profiles=128,configurations=64,
                max_ode_error=max(row['max_ode_error'] for row in reports),max_analytic_error=max(row['max_analytic_error'] for row in reports),
                shape_fields_checked=len(independent),script_sha256=sha(__file__),source_sha256=sources,input_sha256=inputs,rows=reports)
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'input_numerics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key not in ('source_sha256','input_sha256','rows')}),flush=True)


if __name__=='__main__':main()
