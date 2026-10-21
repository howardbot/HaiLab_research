from scipy.io import loadmat
import numpy as np
#Loading .mat file and return TInfo_new structure
def load_mat_session(filepath):
    mat = loadmat(filepath,struct_as_record=False, squeeze_me = True)
    T = mat['TInfo_new']

    #if there is only one trial, then convert it to list
    if isinstance(T,np.ndarray):
        return  T.tolist()
    # will be converted to an object then has _dict_ property
    elif hasattr(T,'_dict_'):
        return [T]
    else:
        raise ValueError("Unexpected structure in TInfo_new")

# Split one UnitT_TT field into a list of per-unit spike-time arrays.
# With squeeze_me=True a multi-unit tetrode loads as an object array (one entry
# per unit), but a single-unit tetrode collapses to that unit's own numeric
# spike array (a scalar if it has one spike), which is still a single unit.
def split_units(value):
    if isinstance(value, np.ndarray) and value.dtype == object:
        return [np.asarray(u, dtype=float).ravel() for u in value]
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 2:
        return [arr[:, i] for i in range(arr.shape[1])]
    return [arr.ravel()]
