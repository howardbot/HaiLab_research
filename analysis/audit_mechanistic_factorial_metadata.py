"""Read-only metadata/known-condition contract before the factorial LIF run."""
import hashlib
import json
from pathlib import Path

import numpy as np

from paired_area_followup import ROOT, PAIRS, load

OUT=ROOT/'results/mechanistic_factorial_audit'
COUNTS=((9,6),(10,13),(8,13),(7,10))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    metadata_path=ROOT/'publication/study_metadata.json';metadata=json.loads(metadata_path.read_text())
    assert metadata['simultaneous_CIP_V3A'] is True
    assert metadata['recording_pairs']==[list(pair) for pair in PAIRS]
    records=[];hashes={str(metadata_path):sha(metadata_path)};design_reference=None
    for names,counts in zip(PAIRS,COUNTS):
        sessions=[load(name) for name in names]
        assert tuple(len(session['labels']) for session in sessions)==counts
        assert len(sessions[0]['trials'])==len(sessions[1]['trials'])==775
        for row,(left,right) in enumerate(zip(sessions[0]['trials'],sessions[1]['trials'])):
            np.testing.assert_array_equal(np.atleast_1d(left.EID),np.atleast_1d(right.EID))
            np.testing.assert_array_equal(np.atleast_1d(left.EventT),np.atleast_1d(right.EventT))
        np.testing.assert_array_equal(sessions[0]['cond'],sessions[1]['cond'])
        design=np.unique(sessions[0]['cond'],axis=0)
        assert design.shape==(96,3)
        assert tuple(map(tuple,[np.unique(design[:,k]) for k in range(3)]))==(
            (0.,20.,40.,60.),(0.,45.,90.,135.,180.,225.,270.,315.),(-1.,0.,1.))
        if design_reference is None:design_reference=design
        else:np.testing.assert_array_equal(design,design_reference)
        # Geometric normal features must not invent distinct surface normals
        # for the eight exported tilt labels of a frontoparallel plane.
        slant=np.deg2rad(design[:,0]);tilt=np.deg2rad(design[:,1])
        normals=np.column_stack([np.sin(slant)*np.cos(tilt),np.sin(slant)*np.sin(tilt),np.cos(slant)])
        zero=design[:,0]==0
        np.testing.assert_array_equal(normals[zero],np.tile([0.,0.,1.],(24,1)))
        empty_ids=[]
        for session in sessions:
            path=ROOT/'data'/f'{session["name"]}.mat';hashes[str(path)]=sha(path)
            empty_ids.append(sum(np.size(getattr(trial,'UnitID',np.array([])))==0 for trial in session['trials']))
            np.testing.assert_array_equal(session['ev'][111],np.zeros(775))
        records.append(dict(pair='/'.join(names),observed_counts=counts,raw_trial_rows=775,
            exact_paired_event_rows=775,exact_paired_condition_rows=775,unique_conditions=96,
            zero_slant_export_labels=int(zero.sum()),unit_id_empty_rows=empty_ids,
            no_cross_session_unit_identity=True))
    OUT.mkdir(parents=True,exist_ok=True)
    result=dict(status='PASS',script_sha256=sha(__file__),input_sha256=hashes,records=records,
        known_condition_columns=['slant_degrees','tilt_degrees','exported_FixDistance_category'],
        design=design_reference.tolist(),
        constraints='FixDistancephysicalunitsunknown:encodecategories,notinventedcm. Surfaceorientationfeaturetiltperiodic;atzeroplantilttagdoesnotdefineadifferentsurfacenormal. Noactualrecordedcellpairconnectionorcrossdayidentitylabel. AllEID111zero/absoluteclockandITIunknown. Speciessourcedfrommetadata,notassumedmarmosetormacaque.',
        species=metadata['species'],animal_count=metadata['animal_count'])
    (OUT/'preflight_metadata.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',pairs=4,event_rows_checked=3100,conditions=96)))


if __name__=='__main__':main()
