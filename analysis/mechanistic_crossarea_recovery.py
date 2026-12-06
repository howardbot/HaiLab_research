"""Restricted simulated-family recovery; never labels real brain structure.

Uses cached observed counts only, no new simulation or real held-out activity.
For each pair/fold use each family's TRAIN-selected strength/current setting.
TRAIN graphs supply three disjoint two-group feature rows each; test only the
two outer graphs. Normalization/centroids use TRAIN features exclusively.
"""
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from paired_area_followup import ROOT
from mechanistic_lif_recovery import extract_features,FEATURE_NAMES,GROUP_POSITION_PAIRS,sha,write_table
from mechanistic_lif_crossarea import FAMILIES

SOURCE=ROOT/'results/simulation_network/mechanistic_crossarea'
OUT=ROOT/'results/mechanistic_crossarea_recovery'


def main():
    manifest=json.loads((SOURCE/'manifest.json').read_text());assert manifest['status']=='complete'
    OUT.mkdir(parents=True,exist_ok=True);records=[];training=[];hashes={};classifiers=[]
    paths=sorted(SOURCE.glob('*_fit.npz'))
    assert len(paths)==16 and set(path.name for path in paths)==set(manifest['output_fit_sha256'])
    for path in paths:
        assert sha(path)==manifest['output_fit_sha256'][path.name];hashes[str(path)]=sha(path)
        with np.load(path) as f:
            area=f['area'];groups=np.unique(f['sim_train_groups']);features=[];labels=[];valid=[]
            all_train=f['all_train_counts'];all_outer=f['all_sim_counts5ms'];indices=f['family_selected_indices']
            train_condition=f['sim_train_conditions'];train_group=f['sim_train_groups'];train_weight=f['sim_train_weights']
            outer_condition=f['sim_conditions'];outer_group=f['sim_groups'];outer_weight=f['sim_weights']
            for family,index in enumerate(indices):
                for graph in range(2):
                    for subset,positions in enumerate(GROUP_POSITION_PAIRS):
                        take=np.isin(train_group,groups[list(positions)])
                        value=extract_features(all_train[index,graph][take],train_condition[take],train_group[take],train_weight[take],area)
                        features.append(value['features']);labels.append(family);valid.append(value['valid'])
                        training.append(dict(pair=str(f['pair']),fold=int(f['fold']),family=FAMILIES[family],graph=graph,subset=subset,valid=value['valid'],invalid_reason=value['invalid_reason']))
            features=np.asarray(features);labels=np.asarray(labels);valid=np.asarray(valid)
            good=valid&np.isfinite(features).all(1)
            mean=features[good].mean(0) if good.any() else np.zeros(len(FEATURE_NAMES))
            sd=np.maximum(features[good].std(0),1e-6) if good.any() else np.ones(len(FEATURE_NAMES))
            centroids=np.full((8,len(FEATURE_NAMES)),np.nan)
            for family in range(8):
                take=good&(labels==family)
                if take.any():centroids[family]=((features[take]-mean)/sd).mean(0)
            classifiers.append(dict(pair=str(f['pair']),fold=int(f['fold']),mean=mean,sd=sd,centroids=centroids,
                valid_counts=np.array([sum(good&(labels==family)) for family in range(8)]),
                features=features,labels=labels,valid=good))
            for family,index in enumerate(indices):
                for graph in range(2):
                    counts=all_outer[index,graph];counts=counts.reshape(len(counts),75,2,len(area)).sum(2)
                    value=extract_features(counts,outer_condition,outer_group,outer_weight,area)
                    distances=np.full(8,np.inf);supported=np.isfinite(centroids).all(1)
                    if value['valid'] and supported.any():distances[supported]=np.sum((centroids[supported]-(value['features']-mean)/sd)**2,axis=1)
                    prediction=int(np.argmin(distances)) if np.isfinite(distances).any() else -1
                    records.append(dict(pair=str(f['pair']),fold=int(f['fold']),true_family=FAMILIES[family],graph=graph,
                        candidate=str(f['candidate_names'][index]),family_fit_eligible=not bool(f['family_no_eligible_candidate'][family]),
                        valid=value['valid'],invalid_reason=value['invalid_reason'],
                        predicted_family=FAMILIES[prediction] if prediction>=0 else 'undefined',correct=prediction==family,
                        all_training_features_valid=bool(good.all())))
    assert len(records)==256 and len(training)==768 and len(classifiers)==16
    write_table(OUT/'predictions.csv',records);write_table(OUT/'training_validity.csv',training)
    np.savez_compressed(OUT/'train_only_classifiers.npz',**{key:np.asarray([row[key] for row in classifiers]) for key in classifiers[0]})
    confusion=np.zeros((8,9),int)
    for row in records:confusion[FAMILIES.index(row['true_family']),FAMILIES.index(row['predicted_family']) if row['predicted_family']!='undefined' else 8]+=1
    total=confusion.sum(1);fraction=confusion/np.maximum(total[:,None],1)
    fig,ax=plt.subplots(figsize=(9.5,6.),constrained_layout=True)
    im=ax.imshow(fraction,cmap='Blues',vmin=0,vmax=1)
    for i in range(8):
        for j in range(9):ax.text(j,i,str(confusion[i,j]),ha='center',va='center',fontsize=9,color='white' if fraction[i,j]>.55 else '#263a47')
    ax.set(xticks=np.arange(9),xticklabels=[*FAMILIES,'undefined'],yticks=np.arange(8),yticklabels=FAMILIES,xlabel='Predicted model family',ylabel='Known simulated family')
    plt.setp(ax.get_xticklabels(),rotation=35,ha='right');fig.colorbar(im,ax=ax,label='Fraction within generating family')
    fig.suptitle('Can sparse observed spikes distinguish these simulated routes?\nTRAIN-only feature scaling and centroids · New outer graphs · Not real-brain structure accuracy',fontsize=11,weight='bold')
    fig.savefig(OUT/'synthetic_route_confusion.png',dpi=175);plt.close(fig)
    payload=dict(status='complete',script_sha256=sha(__file__),input_sha256={**hashes,str(SOURCE/'manifest.json'):sha(SOURCE/'manifest.json'),str(ROOT/'analysis/mechanistic_lif_recovery.py'):sha(ROOT/'analysis/mechanistic_lif_recovery.py')},
        predictions=len(records),training_feature_rows=len(training),correct=sum(row['correct'] for row in records),
        accuracy=float(np.mean([row['correct'] for row in records])),undefined=sum(row['predicted_family']=='undefined' for row in records),
        all_features=FEATURE_NAMES,confusion_counts=confusion.tolist(),families=FAMILIES,
        scope='Restricted8familyconditional-recoverycheck; eachcasefamilyTRAIN-selectedstrength/currents. No real neural activity passed to classifier, noouterfeaturetraining. Fittedcurrent/noise/strengthnuisancescanidentifyfamilies. Graphsreusedacrossfolds;256predictionsarenot256independentcircuits;only8outergraphsacross4pairs. Cannotinterpretasrealanatomyrecoveryaccuracy.')
    (OUT/'manifest.json').write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps({k:payload[k] for k in ('status','predictions','accuracy','undefined')}))


if __name__=='__main__':main()
