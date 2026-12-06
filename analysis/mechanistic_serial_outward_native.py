"""Locate short-interval mismatches by predecessor, phase and simulated cell type."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_native_structure import PAIRS, ROOT, TICK_HZ, load_recording


SOURCE = ROOT / 'results' / 'simulation_network' / 'mechanistic_doublet_tail'
OUT = SOURCE.with_name('mechanistic_serial_outward') / 'predecessor_audit.json'
AREAS = ('CIP', 'V3A')
ARMS = ('prior_selected', 'spike_trace', 'fixed_window', 'cut_tail')
PREVIOUS = ('unknown', '<1', '1–2', '2–5', '5–10', '10–20', '20–50', '≥50')
PHASES = ('0–125', '125–250', '250–375', '375–500')
PREVIOUS_EDGES_MS = (1, 2, 5, 10, 20, 50)
CURRENT_EDGES_MS = (1, 2, 2.5, 3, 3.5, 4, 4.5, 5, 10, 20)
CURRENT = ('<1', '1–2', '2–2.5', '2.5–3', '3–3.5', '3.5–4', '4–4.5', '4.5–5', '5–10', '10–20', '≥20')
SHORT = slice(2, 8)


def ms_to_steps(times, hz):
    return np.rint(np.asarray(times) * hz / 1000).astype(int)


def table(events, weights, n_units, hz):
    """Count unit × predecessor × following interval × phase × onset order."""
    clock, trial, unit = events
    order = np.lexsort((clock, unit, trial))
    clock, trial, unit = (a[order] for a in events)
    hist = np.zeros((n_units, len(PREVIOUS), len(CURRENT), len(PHASES), 2))
    if len(clock) < 2:
        return hist

    gap = np.diff(clock)
    same = (unit[:-1] == unit[1:]) & (trial[:-1] == trial[1:])
    known = np.r_[False, same[:-1]]
    preceding = np.where(known, np.r_[0, gap[:-1]], 0)
    previous_anchor = np.r_[0, clock[:len(clock) - 2]]
    serial = known & (previous_anchor >= 0)
    inside = same & (clock[:-1] >= 0) & (clock[1:] < ms_to_steps(500, hz))
    before = 1 + np.searchsorted(ms_to_steps(PREVIOUS_EDGES_MS, hz), preceding[inside], side='right')
    before[~known[inside]] = 0
    after = np.searchsorted(ms_to_steps(CURRENT_EDGES_MS, hz), gap[inside], side='right')
    phase = clock[:-1][inside] // ms_to_steps(125, hz)
    np.add.at(hist, (unit[:-1][inside], before, after, phase, serial[inside].astype(int)),
              weights[trial[:-1][inside]])
    return hist


def values(hist, exposure):
    matrix = hist.sum(axis=(0, 3, 4))
    shorts = hist[:, :, SHORT, :, :].sum(axis=2)
    rate = shorts.sum(axis=(0, 2, 3)) / exposure
    short_fraction = [float(row[SHORT].sum() / row.sum()) if row.sum() else None for row in matrix]
    return dict(history_counts=matrix.tolist(), short_rate_by_predecessor=rate.tolist(),
                short_fraction_by_predecessor=short_fraction,
                short_rate_by_predecessor_phase=(shorts.sum(axis=(0, 3)) / exposure).tolist(),
                short_rate_by_predecessor_order=(shorts.sum(axis=(0, 2)) / exposure).tolist(),
                short_rate=float(rate.sum()))


def native_events(native, rows):
    events = [(spikes, np.full(len(spikes), trial), np.full(len(spikes), unit))
              for trial in rows for unit, spikes in enumerate(native[trial]) if len(spikes)]
    return tuple(np.concatenate(columns).astype(int) for columns in zip(*events, strict=True))


def native_report():
    reports = {}
    for pair in PAIRS:
        for name in pair:
            recording, native, rows, _, _, weights, _ = load_recording(name)
            n_units = len(recording['labels'])
            exposure_per_unit = .5 * weights.sum()
            hist = table(native_events(native, rows), weights, n_units, TICK_HZ)
            rate = hist[:, :, SHORT].sum(axis=(1, 2, 3, 4)) / exposure_per_unit
            reports[name] = dict(values(hist, exposure_per_unit * n_units), recording_sha256=recording['sha256'],
                                 short_rate_by_unit=dict(zip(recording['labels'], rate.tolist(), strict=True)))
    return reports


def raw_path(source, descriptor):
    path = source / descriptor['raw_path']
    with path.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    if digest != descriptor['raw_sha256']:
        raise ValueError(f'Frozen archive hash mismatch: {path}')
    return path


def simulation_report(source, report):
    all_graphs = []
    pooled = {arm: {name: [] for name in AREAS} for arm in ARMS}
    for case in report['records']:
        for descriptor in case['graphs']:
            path = raw_path(source, descriptor)
            with np.load(path, allow_pickle=False) as raw:
                dt = float(raw['dt_s'])
                hz = round(1 / dt)
                start = round(-float(raw['start_s']) / dt)
                area = raw['area']
                inhibitory = raw['synthetic_inhibitory']
                weights = raw['weights']
                graph = int(raw['graph'])
                if (int(raw['fold']), graph) != (case['fold'], descriptor['graph']):
                    raise ValueError(f'Frozen fold or graph mismatch: {path}')
                exposure_per_unit = .5 * weights.sum()
                arms = {}
                for arm in ARMS:
                    prefix = f'{arm}_graph{graph}_spike_'
                    clock, trial, unit = (raw[prefix + field] for field in ('step', 'trial', 'unit'))
                    hist = table((clock - start, trial, unit), weights, len(area), hz)
                    arms[arm] = {}
                    for index, name in enumerate(AREAS):
                        keep = area == index
                        exposure = keep.sum() * exposure_per_unit
                        region = hist[keep]
                        rates_by_type = {cell_type: values(hist[keep & take], exposure)['short_rate_by_predecessor']
                                         for cell_type, take in (('E', ~inhibitory), ('I', inhibitory))}
                        rates_per_unit = region[:, :, SHORT].sum(axis=(1, 2, 3, 4)) / exposure_per_unit
                        totals = values(region, exposure)
                        arms[arm][name] = dict(short_rate=totals['short_rate'],
                                               short_rate_by_predecessor=totals['short_rate_by_predecessor'],
                                               short_fraction_by_predecessor=totals['short_fraction_by_predecessor'],
                                               short_rate_by_unit=rates_per_unit.tolist(),
                                               short_rate_by_predecessor_type=rates_by_type)
                        pooled[arm][name].append((region, exposure))
                all_graphs.append(dict(fold=case['fold'], graph=graph, raw_sha256=descriptor['raw_sha256'], arms=arms))

    result = {arm: {name: values(np.concatenate([x for x, _ in graphs]), sum(w for _, w in graphs))
                    for name, graphs in areas.items()} for arm, areas in pooled.items()}
    for arm in ARMS:
        archived = np.asarray(report['overall'][arm]['history_events_per_unit_s'])[:, :, 1].sum(axis=1)
        np.testing.assert_allclose([result[arm][name]['short_rate'] for name in AREAS], archived, rtol=0, atol=1e-12)
    return dict(overall=result, graphs=all_graphs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    archive = json.loads((args.source / 'summary.json').read_text())
    if archive['status'] != 'complete' or sorted(row['fold'] for row in archive['records']) != list(range(4)):
        raise ValueError('Expected a complete archived four-fold replay')
    native = native_report()
    archived_native = np.asarray(archive['real_history_events_per_unit_s'])[:, :, 1].sum(axis=1)
    np.testing.assert_allclose([native[f'{name}_4']['short_rate'] for name in AREAS], archived_native, rtol=0, atol=1e-12)
    result = dict(recording_pairs=PAIRS, replay_recording_pair=archive['pair'], predecessor_bins_ms=PREVIOUS,
                  following_bins_ms=CURRENT, stimulus_phase_ms=PHASES,
                  onset_order=('first interval starting at or after onset', 'later interval after onset'),
                  interval_convention='Left inclusive and right exclusive, including both endpoints of the scored interval in [0,500) ms.',
                  prehistory='The predecessor can start before stimulus onset. Unknown means no previous spike was observed on that trial in the available acquisition or simulation window. The window starts and recorded E/I assignments can differ between native and simulation data.',
                  exposure='Rates are weighted intervals per observed unit per second. Simulated E/I rate contributions share the all-unit denominator. Real units have no assigned E/I type.',
                  recording=native, simulation=simulation_report(args.source, archive))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
