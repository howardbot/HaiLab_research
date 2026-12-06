"""Relate recovery-end voltage to later raw same-cell interspike intervals."""

import json
from pathlib import Path

import numpy as np

from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_recoveryvoltage_experiment import OUT, assert_hash, digest, save_json


BANDS_S = ((.0018, .002), (.002, .0022), (.0022, .0024), (.0024, .004), (.004, .010), (.010, np.inf))
KEYS = ('count', 'trial_weight', 'weighted_voltage_mv', 'at_or_above_threshold_weight')


def release_profile(raw, graph, parameters, weights):
    prefix = f'outer_graph{graph}_'
    release = prefix + 'recovery_voltage_release_'
    dt, t0 = parameters['dt_s'], parameters['start_s']
    threshold = parameters['threshold_mv']
    ref_steps = int(round(parameters['refractory_s'] / dt))
    low, high = np.rint((np.array([-.25, 0.]) - t0) / dt).astype(int)
    n_total = len(raw[prefix + 'network_area'])
    stride = int(round((parameters['end_s'] - t0) / dt)) + 1
    steps, trials, units = (raw[prefix + 'spike_' + key].astype(np.int64) for key in ('step','trial','unit'))
    rs, rt, ru = (raw[release + key].astype(np.int64) for key in ('step','trial','unit'))
    rv = raw[release + 'mv']
    trigger = rs - ref_steps
    last_reported = int(round(.010 / dt))
    keep = (trigger >= low) & (trigger + last_reported < high)
    trigger, rt, ru, rv = (x[keep] for x in (trigger, rt, ru, rv))
    event_id = trials * n_total + units
    keys = stride * event_id + steps
    order = np.argsort(keys)
    keys, steps, event_id = (x[order] for x in (keys, steps, event_id))
    target = stride * (rt * n_total + ru) + trigger
    index = np.searchsorted(keys, target)
    assert np.all(index < len(keys)) and np.array_equal(keys[index], target)
    following = np.minimum(index + 1, len(keys) - 1)
    valid = (following > index) & (event_id[following] == event_id[index])
    gap_ticks = np.where(valid, steps[following] - trigger, np.inf)
    spans = np.round(np.asarray(BANDS_S) / dt, 8)
    regions = raw[prefix + 'network_area'][ru]
    inhibitory = raw[prefix + 'network_inhibitory'][ru]
    w = weights[rt]
    totals = np.zeros((2, 2, len(BANDS_S), len(KEYS)))
    for region in (0, 1):
        for cell_class in (0, 1):
            eligible = (regions == region) & (inhibitory == cell_class)
            for band, (start, stop) in enumerate(spans):
                above = gap_ticks < stop if np.isfinite(stop) else np.ones(len(gap_ticks), bool)
                selected = eligible & (gap_ticks >= start) & above
                totals[region, cell_class, band] = (selected.sum(), w[selected].sum(),
                    w[selected] @ rv[selected], w[selected & (rv >= threshold)].sum())
    return totals


def main():
    manifest_path = OUT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['status'] == 'complete' and len(manifest['case_files_sha256']) == 16
    cases = []
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        case_path = OUT / name
        assert_hash(case_path, checksum)
        case = json.loads(case_path.read_text())
        conditions = {}
        for arm in case['variants']:
            if arm['reused']:
                continue
            source = Path(arm['raw_path'])
            assert_hash(source, arm['raw_sha256'])
            with np.load(source, allow_pickle=False) as raw:
                parameters = json.loads(str(raw['parameters_json']))
                weights = balanced_weights(*(raw['sim_' + key] for key in ('conditions','groups','weights')))
                conditions[arm['name']] = [release_profile(raw, graph, parameters, weights).tolist()
                                           for graph in range(2)]
        cases.append(dict(pair=case['pair'], fold=case['fold'], values=conditions))
    variants = [name for name in manifest['variant_names'] if name != 'fine_short']
    aggregates = {}
    for name in variants:
        pooled = np.asarray([case['values'][name] for case in cases]).sum(axis=(0, 1))
        aggregates[name] = dict(totals=pooled.tolist(), reference='voltage before the first eligible firing step')
    bands_ms = [[1000. * low, 1000. * high if np.isfinite(high) else None] for low, high in BANDS_S]
    payload = dict(status='complete', variants=variants, band_boundaries_ms=bands_ms, columns=KEYS,
        regions=['CIP','V3A'], cell_classes=['E','I'], aggregates=aggregates, cases=cases,
        manifest_sha256=digest(manifest_path), source_sha256=digest(Path(__file__)))
    save_json(OUT / 'release_analysis.json', payload)
    for name, summary in aggregates.items():
        x = np.asarray(summary['totals'])
        print(name, 'event count in all bands, CIP/V3A by E/I:', x[...,0].astype(int).tolist())
        average = np.divide(x[...,2], x[...,1], out=np.zeros_like(x[...,1]), where=x[...,1]>0)
        print('mean release voltage (empty shown as zero):', average.round(3).tolist())


if __name__ == '__main__':
    main()
