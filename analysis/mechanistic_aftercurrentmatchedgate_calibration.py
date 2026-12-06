"""Freeze synthetic recruitment budgets for phase-matched aftercurrent selectors."""

import json

import numpy as np

from audit_mechanistic_aftercurrentheterogeneity import matched_triggers, own_spike_history
from audit_mechanistic_aftercurrentlocalgate import event_components, matched_event_index
from audit_mechanistic_terminaldepression import event_data
from mechanistic_lif import Parameters


PHASE_EDGES_S = np.array([0., .025, .050, .075, .100])
VISUAL_THRESHOLD = .50
UINT_SCALE = float(2**53)


def event_hash(step, trial, unit, hash_seed):
    """Counter-based pseudorandom mark, independent of processing order and outcomes."""
    step, trial, unit, seed = (np.asarray(field, dtype=np.uint64) for field in (step, trial, unit, hash_seed))
    # Each pinned simulation uses at most 17,500 steps, 192 trials and 43 cells.
    mask = (step < 2**24) & (trial < 2**20) & (unit < 2**20)
    if not np.all(mask) or np.any(seed >= 2**32):
        raise ValueError('Aftercurrent event exceeds hash packing range')
    code = (step << np.uint64(40)) | (trial << np.uint64(20)) | unit
    with np.errstate(over='ignore'):
        value = code + (seed ^ np.uint64(0xD6403F8D)) * np.uint64(0xD1342543DE82EF95)
        value = value + np.uint64(0x9E3779B97F4A7C15)
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return value ^ (value >> np.uint64(31))


def uniform_draw(step, trial, unit, hash_seed):
    """Uniform-like marks in [0,1), quantized to the binary64 mantissa."""
    return (event_hash(step, trial, unit, hash_seed) >> np.uint64(11)).astype(float) / UINT_SCALE


def phase_edges_start_ticks(origin_s, dt_s):
    """Declare integer-grid coordinate boundaries for the START gate clock."""
    bounds = np.rint((PHASE_EDGES_S - origin_s) / dt_s).astype(np.int64)
    if not np.allclose(PHASE_EDGES_S, origin_s + bounds * dt_s, rtol=0., atol=2e-13):
        raise ValueError('Phase boundaries must lie on the simulation grid')
    return bounds


def phase_index(end_step, origin_s, dt_s):
    """Find START phase of spike-producing step given its logged END tick."""
    return np.searchsorted(phase_edges_start_ticks(origin_s, dt_s), np.asarray(end_step) - 1, side='right') - 1


def cutoff_from_count(drive, marks, count):
    """Exact top-count cut, including deterministic arbitration of repeated drive values."""
    if not 0 <= count <= len(drive):
        raise ValueError('The visual recruitment count must not exceed eligible events')
    if count == 0:
        return np.inf, np.uint64(0), False, 0
    if count == len(drive):
        return -np.inf, np.uint64(0), False, count
    cutoff = float(np.partition(drive, len(drive) - count)[len(drive) - count])
    strictly_above = np.count_nonzero(drive > cutoff)
    tied = marks[drive == cutoff]
    remaining = count - strictly_above
    if remaining < 1 or remaining > len(tied) or len(np.unique(tied)) != len(tied):
        raise ValueError('The local threshold cannot be resolved to its exact archived count')
    upper = np.partition(tied, remaining - 1)[remaining - 1]
    included = (drive > cutoff) | ((drive == cutoff) & (marks <= upper))
    np.testing.assert_equal(np.count_nonzero(included), count)
    return cutoff, upper, True, strictly_above


def local_selected(drive, threshold, ties, tie_upper, mark):
    """Apply exactly the same strict-cut/threshold-tie convention to new launches."""
    return (drive > threshold) | (ties & (drive == threshold) & (mark <= tie_upper))


def uniform_selected(share, upper, mark):
    """Apply a frozen quantile of deterministic hash marks rather than redrawing a budget."""
    return (share > 0.) & ((share >= 1.) | (mark <= upper))


def freeze_calibration(step, trial, unit, region, drive, raw_visual, p, hash_seed):
    """Use only emitted synthetic baseline events to freeze all matching quantities."""
    if not np.isfinite(drive).all() or not np.isfinite(raw_visual).all():
        raise ValueError('Calibration input must be finite')
    phase = phase_index(step, p.start_s, p.dt_s)
    number = len(PHASE_EDGES_S) - 1
    thresholds = np.full((number, 2), np.inf)
    ties_upper = np.zeros((number, 2), dtype=np.uint64)
    ties_enabled = np.zeros((number, 2), dtype=bool)
    uniform_upper = np.zeros((number, 2), dtype=np.uint64)
    eligible_counts = np.zeros((number, 2), dtype=np.int64)
    target_counts = np.zeros((number, 2), dtype=np.int64)
    strict_counts = np.zeros((number, 2), dtype=np.int64)
    marks = event_hash(step, trial, unit, hash_seed)
    for cell in np.ndindex(thresholds.shape):
        window, area = cell
        take = (phase == window) & (region == area) & (raw_visual > 0.)
        target = np.count_nonzero(take & (raw_visual >= VISUAL_THRESHOLD))
        eligible_counts[cell] = np.count_nonzero(take)
        target_counts[cell] = target
        result = cutoff_from_count(drive[take], marks[take], target)
        thresholds[cell], ties_upper[cell], ties_enabled[cell], strict_counts[cell] = result
        if 0 < target < eligible_counts[cell]:
            subset = marks[take]
            uniform_upper[cell] = np.partition(subset, target - 1)[target - 1]
            np.testing.assert_equal(np.count_nonzero(subset <= uniform_upper[cell]), target)
    share = np.divide(target_counts, eligible_counts, out=np.zeros(thresholds.shape), where=eligible_counts > 0)
    return dict(phase_edges_s=PHASE_EDGES_S.copy(), share_by_bin_area=share, threshold_pa_by_bin_area=thresholds,
                tie_hash_upper_by_bin_area=ties_upper, tie_enabled_by_bin_area=ties_enabled,
                uniform_hash_upper_by_bin_area=uniform_upper,
                eligible_counts=eligible_counts, target_counts=target_counts, strictly_above_counts=strict_counts,
                hash_seed=np.uint64(hash_seed))


def calibrate(resource, visual, graph):
    """Recover END-sampled drive using intact synthetic poses, not changed candidate events."""
    prefix = f'outer_graph{graph}_'
    if str(resource['variant_name']) != 'resource_recovery_e':
        raise ValueError('Phase recruitment calibration requires the intact synthetic run')
    p = Parameters(**json.loads(str(resource['parameters_json'])))
    if visual is not None:
        np.testing.assert_array_equal(resource['input_profile_exc_drive'], visual['input_profile_exc_drive'])
        np.testing.assert_array_equal(resource[prefix + 'simulation_seed'], visual[prefix + 'simulation_seed'])
        np.testing.assert_array_equal(resource[prefix + 'network_graph_seed'], visual[prefix + 'network_graph_seed'])
    targets = resource[prefix + 'marginalburst_units']
    area = resource[prefix + 'network_area']
    n_trials = int(resource[prefix + 'n_trials'])
    checks = np.full(n_trials, 1. / n_trials)
    train = event_data(resource, prefix, p, checks)
    own = own_spike_history(train, targets, len(area), n_trials, p.dt_s)
    trigger = matched_triggers(resource, prefix, p, own, train[-1], replay_noise=False)
    expected_local = event_components(resource, prefix, p, train, own, targets)
    # Release stores the exact pre-reset fast-background value from the synthetic controller.
    # A trigger near run end has no release row, but it is outside every calibrated phase.
    hold = int(round(p.refractory_s / p.dt_s))
    resolved = own['step'] + hold <= train[-1]
    verified_drive = expected_local.copy()
    verified_drive[resolved] = resource[prefix + 'recovery_input_release_drive_pa']
    np.testing.assert_allclose(verified_drive, expected_local, rtol=0., atol=3e-10)
    trigger_index = matched_event_index(own, trigger, train[-1])
    eligible = (phase_index(trigger['step'], p.start_s, p.dt_s) >= 0) & (
        phase_index(trigger['step'], p.start_s, p.dt_s) < len(PHASE_EDGES_S) - 1)
    assert np.all(resolved[trigger_index][eligible])
    drive = verified_drive[trigger_index]
    region = area[trigger['unit']]
    raw_visual = resource['input_profile_exc_drive'][trigger['step'] - 1, region]
    seed = int(resource[prefix + 'network_graph_seed'])
    return freeze_calibration(trigger['step'], trigger['trial'], trigger['unit'], region, drive, raw_visual, p, seed)
