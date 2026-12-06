# src/LatencyFeatures.py
import numpy as np
from .Loader import split_units

def extract_latency_matrix(T, window=(0, 0.4), max_latency=np.inf):
    """
    Returns latency matrix: trials × neurons
    Each entry is the first spike time (after stimulus onset) for that neuron in that trial
    """
    trial0 = T[0]
    neuron_map = []
    for tt in range(1, 9):
        field = f'UnitT_TT{tt}'
        if hasattr(trial0, field):
            units = split_units(getattr(trial0, field))
            for idx in range(len(units)):
                neuron_map.append((tt, idx))

    latency_matrix = []

    for trial in T:
        # Get stim onset
        stim_time = None
        if hasattr(trial, 'EID') and hasattr(trial, 'EventT'):
            eid = np.atleast_1d(trial.EID)
            idx = np.where(eid == 118)[0]
            if len(idx) > 0:
                stim_time = trial.EventT[idx[0]]
        if stim_time is None:
            continue

        latencies = []
        for tt, unit_idx in neuron_map:
            field = f'UnitT_TT{tt}'
            if hasattr(trial, field):
                units = split_units(getattr(trial, field))
                if unit_idx < len(units):
                    rel_spikes = units[unit_idx] - stim_time
                    valid = rel_spikes[(rel_spikes >= window[0]) & (rel_spikes <= window[1])]
                    if len(valid) > 0:
                        latencies.append(np.min(valid))
                        continue
            latencies.append(np.nan)  # no spike = NaN
        latency_matrix.append(latencies)

    return np.array(latency_matrix)
