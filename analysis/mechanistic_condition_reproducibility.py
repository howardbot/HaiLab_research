"""TRAIN-only leave-one-export-group-out condition reproducibility diagnostic.

No LIF run/fit. For every frozen outerfold, use ONLY its sixTRAINgroups. Each
innerheld group is predicted from the otherfive: blind mean and condition mean
shrunk with fixedlambda .25/1. No heldgroup mean/rate/count or outerdata enters
a predictor. Duplicate rawrows are inverse-multiplicity weighted within cells.
Negative gains remain; overlapping folds/groups are not biological replicates.
"""
import csv,json,time
from pathlib import Path
import numpy as np
import mechanistic_crossarea_experiment as cross
fit=cross.fit
ROOT=fit.lif.ROOT
OUT=ROOT/'results/mechanistic_condition_reproducibility'
LAMBDAS=(.25,1.)


def cell_grid(counts,condition,groups,weights,train):
    c=np.asarray(condition);g=np.asarray(groups);w=np.asarray(weights,float);train=np.asarray(train,bool)
    available=np.unique(g[train]);conditions=np.unique(c[train])
    if len(available)!=6 or not np.array_equal(conditions,np.arange(96)):raise ValueError('SixTRAINgroups andall96conditions required')
    grid=np.empty((6,96,*counts.shape[1:]),float);multiplicity=np.empty((6,96),int)
    for i,group in enumerate(available):
        for cond in conditions:
            take=train&(g==group)&(c==cond)
            if not take.any():raise ValueError('Missing TRAINgroup-conditioncell')
            grid[i,cond]=np.average(counts[take],axis=0,weights=w[take]);multiplicity[i,cond]=take.sum()
    return grid,available,multiplicity


def predict(other,lam):
    """Features only sourcecondition; absolutely no heldgroup target input."""
    blind=other.mean(axis=(0,1));condition=other.mean(axis=0)
    return blind,np.broadcast_to(blind,condition.shape)+lam*(condition-blind)


def checks():
    # Stable knowncondition modulation transfers to the unobserved group.
    x=np.tile(np.arange(4,dtype=float)[None,:,None],(5,1,1));blind,p=predict(x,1.)
    np.testing.assert_array_equal(p[:,0],np.arange(4));np.testing.assert_allclose(blind,[1.5])
    _,shrunk=predict(x,.25);np.testing.assert_allclose(shrunk[:,0],1.5+.25*(np.arange(4)-1.5))
    # Predictor has no heldgroup argument and staysbitidentical if independent
    # heldoutdata are poisoned. Condition-agnostic data yield zero effect.
    before=predict(x,.25)[1].copy();held=np.zeros((4,1));held[:]=1e9
    np.testing.assert_array_equal(before,predict(x,.25)[1]);constant=np.ones_like(x)*7
    np.testing.assert_array_equal(predict(constant,1.)[1],np.ones((4,1))*7)


def main():
    checks();manifest=json.loads((cross.OUT/'manifest.json').read_text())
    if manifest['rows']['fits']!=16:raise ValueError('Frozen completecrossarea manifest required')
    if OUT.exists() and any(OUT.iterdir()):raise ValueError('Newempty outputdirectory required')
    paths=[Path(__file__),Path(fit.__file__),Path(cross.__file__),cross.OUT/'manifest.json']
    paths.extend(cross.OUT/name for name in manifest['output_fit_sha256']);hashes={str(path):fit.sha(path) for path in paths}
    for name,digest in manifest['output_fit_sha256'].items():assert hashes[str(cross.OUT/name)]==digest
    unit_rows=[];area_rows=[];case_summary=[];started=time.monotonic();sources={}
    for names in fit.coarse.PAIRS:
        data=fit.real_data(names);sources.update(data['sources']);pair='/'.join(names);tag='_'.join(names);area=data['area']
        # Scored0..500ms consists of50fixed10msbins after25baselinebins.
        post=data['binned_counts'][:,25:];totals=post.sum(1)
        curves=np.stack([post[:,:,area==a].mean(2)/.01 for a in (0,1)],axis=2)
        for fold,testgroups in enumerate(fit.coarse.FOLDS):
            train=~np.isin(data['group'],testgroups);path=cross.OUT/f'{tag}_fold{fold}_fit.npz'
            with np.load(path,allow_pickle=False) as saved:
                np.testing.assert_array_equal(data['source_rows'][train],saved['train_rows'])
            uc,groups,multiplicity=cell_grid(totals,data['condition'],data['group'],data['weights'],train)
            pc,pcgroups,_=cell_grid(curves,data['condition'],data['group'],data['weights'],train);np.testing.assert_array_equal(groups,pcgroups)
            fold_units=[];fold_areas=[]
            for hold,group in enumerate(groups):
                others=np.arange(6)!=hold
                for lam in LAMBDAS:
                    ub,up=predict(uc[others],lam);pb,pp=predict(pc[others],lam)
                    ublind=((uc[hold]-ub)**2).mean(0);umse=((uc[hold]-up)**2).mean(0)
                    pblind=((pc[hold]-pb)**2).mean((0,1));pmse=((pc[hold]-pp)**2).mean((0,1))
                    context=dict(pair=pair,fold=fold,inner_held_group=int(group),source_groups=';'.join(map(str,groups[others])),lambda_=lam,n_source_groups=5,n_conditions=96)
                    for unit,label in enumerate(data['unit_labels']):
                        row=dict(context,area=('CIP','V3A')[area[unit]],unit=str(label),blind_count_mse=float(ublind[unit]),condition_count_mse=float(umse[unit]),
                            count_mse_reduction=float(ublind[unit]-umse[unit]),count_fraction_reduction=float((ublind[unit]-umse[unit])/ublind[unit]) if ublind[unit]>0 else None)
                        unit_rows.append(row);fold_units.append(row)
                    for a,aname in enumerate(('CIP','V3A')):
                        row=dict(context,area=aname,blind_curve_mse_hz2=float(pblind[a]),condition_curve_mse_hz2=float(pmse[a]),
                            curve_mse_reduction_hz2=float(pblind[a]-pmse[a]),curve_fraction_reduction=float((pblind[a]-pmse[a])/pblind[a]) if pblind[a]>0 else None)
                        area_rows.append(row);fold_areas.append(row)
            for lam in LAMBDAS:
                for a,aname in enumerate(('CIP','V3A')):
                    u=[row for row in fold_units if row['lambda_']==lam and row['area']==aname];p=[row for row in fold_areas if row['lambda_']==lam and row['area']==aname]
                    blind_u=float(np.mean([row['blind_count_mse'] for row in u]));model_u=float(np.mean([row['condition_count_mse'] for row in u]));blind_p=float(np.mean([row['blind_curve_mse_hz2'] for row in p]));model_p=float(np.mean([row['condition_curve_mse_hz2'] for row in p]))
                    by_unit={str(label):[row for row in u if row['unit']==str(label)] for label in data['unit_labels'][area==a]}
                    case_summary.append(dict(pair=pair,fold=fold,area=aname,lambda_=lam,n_units=int(sum(area==a)),TRAINgroups=';'.join(map(str,groups)),heldout_outer_groups_not_used=';'.join(map(str,testgroups)),
                        duplicate_raw_rows_collapsed=int((multiplicity-1).sum()),blind_count_mse=blind_u,condition_count_mse=model_u,count_fraction_reduction=1-model_u/blind_u,
                        units_with_positive_aggregate_count_reduction=sum(sum(row['count_mse_reduction'] for row in rows)>0 for rows in by_unit.values()),
                        blind_curve_mse_hz2=blind_p,condition_curve_mse_hz2=model_p,curve_fraction_reduction=1-model_p/blind_p,positive_inner_group_curve_reductions=sum(row['curve_mse_reduction_hz2']>0 for row in p)))
    OUT.mkdir(parents=True,exist_ok=True);fit.write(OUT/'unit_logo.csv',unit_rows);fit.write(OUT/'area_curve_logo.csv',area_rows);fit.write(OUT/'case_summary.csv',case_summary)
    pooled=[]
    for pair in (*('/'.join(names) for names in fit.coarse.PAIRS),'all'):
        for lam in LAMBDAS:
            for aname in ('CIP','V3A','both'):
                rows=[row for row in case_summary if (pair=='all' or row['pair']==pair) and row['lambda_']==lam and (aname=='both' or row['area']==aname)]
                bu=float(np.mean([row['blind_count_mse'] for row in rows]));mu=float(np.mean([row['condition_count_mse'] for row in rows]));bp=float(np.mean([row['blind_curve_mse_hz2'] for row in rows]));mp=float(np.mean([row['condition_curve_mse_hz2'] for row in rows]))
                pooled.append(dict(pair=pair,area=aname,lambda_=lam,case_area_rows=len(rows),blind_count_mse=bu,condition_count_mse=mu,count_fraction_reduction=1-mu/bu,blind_curve_mse_hz2=bp,condition_curve_mse_hz2=mp,curve_fraction_reduction=1-mp/bp,
                    positive_case_count_reductions=sum(row['count_fraction_reduction']>0 for row in rows),positive_case_curve_reductions=sum(row['curve_fraction_reduction']>0 for row in rows)))
    fit.write(OUT/'summary.csv',pooled)
    for path,digest in hashes.items():assert fit.sha(path)==digest
    assert sources==manifest['mat_sha256']
    payload=dict(status='complete',script_sha256=fit.sha(__file__),input_sha256=hashes,mat_sha256=sources,output_csv_sha256={path.name:fit.sha(path) for path in OUT.glob('*.csv')},elapsed_s=time.monotonic()-started,
        predictors='OnlysixfrozenTRAINgroups; eachinnerheldgroup predictedfromotherfive. Blindotherfivegrandmean; conditionprediction=blind+fixedlambda(.25 or1)*(otherfiveconditionmean−blind). No heldgroup mean/count/rate/normalization andnoouterdata inpredictors. Duplicateexportrowsweightedwithincells. NoLIFfit/run.',
        metrics='Per-unit0..500msspikecountMSE andper-area96condition×50ten-msbin unitmeanHzcurveMSE. Signedreductionskeptincludingnegative. Caseareasareequalweightinpooledsummary; per-unitrowsavailable. CountandcurvegainsdoNOTisolatecountpreservingtemporalshape.',
        scope='ExploratoryTRAIN-onlyreproducibilitydiagnostic; folds/groupsoverlap,oneanimal/notindependentbiologicalreplicates. No automaticadoptionorparameterselectionbasedonnoise. Proposedknownconditiondrivewouldstillrequiregenerativemodelfitandnewheldoutvalidation.',rows=dict(unit_logo=len(unit_rows),area_curve_logo=len(area_rows),case_summary=len(case_summary),summary=len(pooled)))
    (OUT/'manifest.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');print(json.dumps([row for row in pooled if row['pair']=='all'],indent=2))


if __name__=='__main__':main()
