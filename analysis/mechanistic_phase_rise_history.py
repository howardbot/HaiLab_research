"""Same frozen-window history diagnostic applied to five phase/rise arms with two TRAIN selectors."""
import json
from pathlib import Path

import numpy as np

from mechanistic_lif_validation import ROOT, sha
from simulation_statistics import collapse_group_condition_cells, condition_group_residuals
from two_area_spiking import write_table

OUT = ROOT / "results/simulation_network/mechanistic_lif_phase_rise"
PLAN = ROOT / "simulation_network/mechanistic_combined_history_plan_zh.md"


def correlation(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x-x.mean(0), y-y.mean(0)
    norm = np.sqrt(np.sum(x*x, axis=0)*np.sum(y*y, axis=0))
    return np.divide(np.sum(x*y, axis=0), norm, out=np.full(np.shape(norm), np.nan), where=norm>1e-12)


def evaluate(counts, condition, group, weights, area):
    # counts cover [-250,500) ms, 5 ms bins. No overlapping time windows.
    assert counts.shape[1] == 150
    nunit = counts.shape[2]
    values = np.concatenate([counts[:, lo:hi].sum(1) for lo, hi in ((60,70),(70,90),(90,150))], axis=1)
    cells, c, g, w = collapse_group_condition_cells(values, condition, group, weights)
    residual = condition_group_residuals(cells, c, g, w).reshape(len(cells), 3, nunit)
    rows = []
    for a, name in enumerate(("CIP", "V3A")):
        early = residual[:, 0, area == a]
        for wi, window in ((1,"middle100_200"),(2,"late200_500")):
            later = residual[:, wi, area == a]
            unit_r = correlation(early, later)
            defined = np.isfinite(unit_r)
            pop = correlation(early.mean(1), later.mean(1))
            rows.append(dict(area=name, later_window=window, population_r=float(pop),
                mean_unit_r=float(np.mean(unit_r[defined])) if defined.any() else np.nan,
                defined_units=int(defined.sum()), total_units=len(unit_r),
                cells=len(cells), conditions=len(np.unique(c)), groups=len(np.unique(g))))
    return rows


def checks():
    x=np.arange(20.).reshape(10,2)
    np.testing.assert_allclose(correlation(x, -x), [-1.,-1.])
    assert np.isnan(correlation(np.ones(10), np.arange(10.)))
    c=np.tile(np.arange(4),3);g=np.repeat(np.arange(3),4);a=np.array([0,1])
    z=np.array([1.,-1.,-1.,1., -1.,1.,1.,-1., 0.,0.,0.,0.])
    # Additive condition/group offsets vanish, leaving exact opposite residuals.
    counts=np.zeros((12,150,2));base=10+c+g
    counts[:,60,:]=(base+z)[:,None];counts[:,70,:]=(base-z)[:,None];counts[:,90,:]=(base+z)[:,None]
    rows=evaluate(counts,c,g,np.ones(12),a)
    duplicate=evaluate(np.repeat(counts,2,axis=0),np.repeat(c,2),np.repeat(g,2),np.full(24,.5),a)
    assert rows==duplicate
    for row in rows:
        np.testing.assert_allclose(row['population_r'], -1. if row['later_window'].startswith('middle') else 1.)


def main():
    checks()
    manifest=json.loads((OUT/'manifest.json').read_text())
    paths=sorted(OUT.glob('*_fit.npz'));assert len(paths)==16
    rows=[];hashes={str(PLAN.relative_to(ROOT)):sha(PLAN)}
    for path in paths:
        assert sha(path)==manifest['output_fit_sha256'][path.name]
        hashes[str(path.relative_to(ROOT))]=sha(path)
        with np.load(path) as s:
            context=dict(pair=str(s['pair']),fold=int(s['fold']))
            real=evaluate(s['real_counts5ms'],s['real_conditions'],s['real_groups'],s['real_weights'],s['area'])
            rows.extend(dict(**context,model='recording',graph=-1,**r) for r in real)
            names=list(map(str,s['mechanism_names']));draws=list(s['all_sim_counts5ms'])
            cases=list(zip(names,draws))+[('selected',s['sim_counts5ms']),('legacy_coarse',s['legacy_sim_counts5ms'])]
            for name,graphs in cases:
                for gi,counts in enumerate(graphs):
                    output=evaluate(counts,s['sim_conditions'],s['sim_groups'],s['sim_weights'],s['area'])
                    rows.extend(dict(**context,model=name,graph=gi,**r) for r in output)
    write_table(OUT/'spike_history.csv',rows)
    summary=[]
    for pair in [*sorted({r['pair'] for r in rows}),'all']:
        for name in ['recording',*names,'selected','legacy_coarse']:
            for area in ('CIP','V3A'):
                for window in ('middle100_200','late200_500'):
                    take=[r for r in rows if (pair=='all' or r['pair']==pair) and r['model']==name and r['area']==area and r['later_window']==window]
                    pop=[r['population_r'] for r in take if np.isfinite(r['population_r'])]
                    unit=[r['mean_unit_r'] for r in take if np.isfinite(r['mean_unit_r'])]
                    summary.append(dict(pair=pair,model=name,area=area,later_window=window,
                        population_r=float(np.mean(pop)) if pop else np.nan,
                        mean_unit_r=float(np.mean(unit)) if unit else np.nan,
                        defined_population_entries=len(pop), defined_unit_mean_entries=len(unit),
                        undefined_unit_entries=sum(r['total_units']-r['defined_units'] for r in take),n_rows=len(take)))
    write_table(OUT/'spike_history_summary.csv',summary)
    for path in (OUT/'manifest.json',Path(__file__).with_name('simulation_statistics.py')):
        hashes[str(path.relative_to(ROOT))]=sha(path)
    (OUT/'spike_history_manifest.json').write_text(json.dumps(dict(script_sha256=sha(__file__),input_sha256=hashes,
        scope='Fixed additional descriptive output constraint. All models retained; no selection or parameter change. No real/sim neuron identity pairing; no causal or independent-replicate inference.'),indent=2)+'\n')
    print(json.dumps(dict(status='complete',rows=len(rows),summary_rows=len(summary))))


if __name__=='__main__':main()
