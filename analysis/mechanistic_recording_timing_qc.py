"""Audit the native recorded timing endpoint without altering source timestamps."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

import mechanistic_aftercurrentmatchedgate_visual as previous
from mechanistic_clockrefine_experiment import ROOT, digest, save_json
from paired_area_followup import PAIRS, load


OUT = ROOT / 'results' / 'mechanistic_recording_timing_qc'
TICK_HZ = 30_000
FOCAL_S = .05
TICKS = np.arange(54, 72)
BANDS = {'shifted_down_one_tick': (59, 65), 'primary': (60, 66),
         'shifted_up_one_tick': (61, 67), 'broad': (54, 72)}


def focal_histogram(ticks):
    gaps = np.diff(ticks)
    anchors = ticks[1:-1]
    select = ((anchors >= 1500) & (anchors < 3000) & (ticks[2:] < 7500)
              & (gaps[:-1] > 0) & (gaps[:-1] < 360)
              & (gaps[1:] >= TICKS[0]) & (gaps[1:] <= TICKS[-1]))
    return np.bincount(gaps[1:][select] - TICKS[0], minlength=len(TICKS))


def band_counts(histogram, name):
    lower, upper = BANDS[name]
    return histogram[..., (TICKS >= lower) & (TICKS < upper)].sum(axis=-1)


def audit_recording(name):
    recording = load(name)
    start, stop, anchor = (recording['ev'][code] for code in (111, 112, 118))
    assert np.all(np.isfinite(anchor)) and np.all((start <= anchor) & (anchor + .25 <= stop))
    n_units = len(recording['labels'])
    histogram = np.zeros((len(anchor), n_units, len(TICKS)), dtype=np.int64)
    order_errors = np.zeros(n_units, dtype=np.int64)
    stamp_counts = np.zeros((n_units, 5), dtype=np.int64)
    gap_counts = np.zeros((n_units, 2), dtype=np.int64)
    poststim_under_1ms = np.zeros(histogram.shape[:2], dtype=bool)
    max_tick_residual = 0.
    for row, unit_trains in enumerate(recording['spikes']):
        for unit, stamps in enumerate(unit_trains):
            delta = np.diff(stamps)
            order_errors[unit] += np.any(delta < 0)
            inside = (stamps >= start[row]) & (stamps < stop[row])
            original = (stamps - anchor[row]) * TICK_HZ
            ticks = np.rint(original).astype(np.int64)
            if ticks.size:
                max_tick_residual = max(max_tick_residual, float(abs(original - ticks).max()))
            valid = np.unique(ticks[inside])
            stamp_counts[unit] += [len(stamps), (stamps < start[row]).sum(), (stamps == stop[row]).sum(),
                                   (stamps > stop[row]).sum(), np.count_nonzero(inside) - len(valid)]
            gaps = np.diff(valid)
            gap_counts[unit] += [gaps.size, np.count_nonzero(gaps < 30)]
            poststim_under_1ms[row, unit] = np.any((valid[:-1] >= 0) & (valid[1:] < 15000) & (gaps < 30))
            raw = focal_histogram(np.sort(ticks))
            cleaned = focal_histogram(valid)
            np.testing.assert_array_equal(raw, cleaned, err_msg=f'{name} trial {row + 1} unit {unit + 1}')
            histogram[row, unit] = cleaned
    assert max_tick_residual < 1e-4
    units = []
    for unit, label in enumerate(recording['labels']):
        total, before, at_end, after, duplicates = map(int, stamp_counts[unit])
        n_gaps, short_gaps = map(int, gap_counts[unit])
        units.append(dict(unit=label, timestamps=total, before_trial_start=before, at_trial_end=at_end,
                          after_trial_end=after,
                          repeated_in_bounds_tick=duplicates, unsorted_arrays=int(order_errors[unit]),
                          within_trial_isi=n_gaps, isi_under_1ms=short_gaps,
                          isi_under_1ms_fraction=short_gaps / n_gaps if n_gaps else None,
                          full_export_primary_events=int(band_counts(histogram[:, unit], 'primary').sum())))
    return dict(file=name, sha256=recording['sha256'], trials=len(anchor), units=units,
                max_tick_residual=max_tick_residual, histogram=histogram, poststim_under_1ms=poststim_under_1ms)


def compare_fold(case, recordings, score_rows):
    path = Path(case['parent_fit_path'])
    assert digest(path) == case['parent_fit_sha256']
    output = []
    with np.load(path, allow_pickle=False) as fit:
        rows = fit['test_rows']
        weights = previous.timing.clock.balanced_weights(*(fit['real_' + key] for key in ('conditions', 'groups', 'weights')))
        files = json.loads(str(fit['mat_sources_json']))
        for region, name in enumerate(case['pair'].split('/')):
            recording = recordings[name]
            assert files[name] == recording['sha256']
            mask = fit['area'] == region
            histogram = recording['histogram'][rows]
            weighted = np.einsum('r,rut->ut', weights, histogram) / FOCAL_S
            primary = band_counts(weighted, 'primary')
            model = []
            for graph in range(2):
                score = score_rows[case['pair'], case['fold'], graph]
                np.testing.assert_allclose(primary, np.asarray(score['recording']['per_unit_primary_bin'])[mask],
                                           rtol=0., atol=1e-11, err_msg=name)
                model.append(np.asarray(score[previous.VISUAL]['per_unit_primary_bin'])[mask])
            output.append((name, dict(rows=rows.copy(), numerator=histogram.sum(axis=0), weighted=weighted,
                                      matched_model=np.asarray(model))))
    return output


def summarize_recording(folds, recording):
    rows = np.concatenate([f['rows'] for f in folds])
    assert len(rows) == len(np.unique(rows))
    raw = np.sum([f['numerator'] for f in folds], axis=0)
    weighted = np.mean([f['weighted'] for f in folds], axis=0)
    counts = band_counts(raw, 'primary')
    real = band_counts(weighted, 'primary')
    simulated = np.concatenate([f['matched_model'] for f in folds]).mean(axis=0)
    focal_by_trial_unit = band_counts(recording['histogram'][rows], 'primary')
    assert focal_by_trial_unit.sum() == counts.sum()
    marked = recording['poststim_under_1ms'][rows]
    stress_test = dict(flagged_unit_trials=int(marked.sum()), all_unit_trials=marked.size,
                       focal_events_in_flagged_unit_trials=int(focal_by_trial_unit[marked].sum()),
                       focal_trials=int(np.count_nonzero(focal_by_trial_unit.any(axis=1))),
                       unweighted_full_density=float(focal_by_trial_unit.mean() / FOCAL_S),
                       unweighted_density_after_omitting_flagged_unit_trials=float(focal_by_trial_unit[~marked].mean() / FOCAL_S))
    remove = []
    for idx, source in enumerate(recording['units']):
        mask = np.arange(len(real)) != idx
        remove.append(dict(unit=source['unit'], scored_target_events=int(counts[idx]),
                           original_score_density_per_unit_s=float(real[idx]),
                           observed_density_after_same_unit_omission=float(real[mask].mean()),
                           model_density_after_same_unit_omission=float(simulated[mask].mean()),
                           signed_gap_after_same_unit_omission=float((real[mask] - simulated[mask]).mean())))
    return dict(scored_trials=len(rows), model=previous.VISUAL, target_events=int(counts.sum()),
                observed_density=float(real.mean()), model_density=float(simulated.mean()),
                raw_count_by_target_gap_tick=raw.sum(axis=0).tolist(),
                observation_band_sensitivity={name: float(band_counts(weighted, name).mean()) for name in BANDS},
                sub_1ms_unit_trial_sensitivity=stress_test, unit_omission_sensitivity=remove)


def render(sessions, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6), layout='constrained', sharey='row',
                             gridspec_kw={'height_ratios': [1.5, 1]})
    primary = (TICKS >= 60) & (TICKS < 66)
    for column, name in enumerate(('CIP_2', 'V3A_1')):
        focal = sessions[name]['focal']
        histogram, density = axes[:, column]
        histogram.bar(TICKS / 30, focal['raw_count_by_target_gap_tick'], width=.027,
                      color=np.where(primary, '#116d6d', '#94a4ad'))
        histogram.set(title=name, xlabel='Native interspike interval (ms)', xticks=(1.8, 2., 2.2, 2.4))
        for y, prefix, color in ((1, 'observed', '#263642'), (0, 'model', '#b25c40')):
            full = focal[f'{prefix}_density']
            omitted = [row[f'{prefix}_density_after_same_unit_omission'] for row in focal['unit_omission_sensitivity']]
            density.hlines(y, min(omitted), max(omitted), color=color, linewidth=3)
            density.plot(full, y, marker='D', color=color, markersize=6)
        density.set(xlim=(0, 1.72), ylim=(-.55, 1.55), yticks=(0, 1),
                    yticklabels=('Visual-gate simulation', 'Recording'), xlabel='Target intervals per unit per second')
        for axis in (histogram, density):
            axis.spines[['top', 'right']].set_visible(False)
            axis.set_axisbelow(True)
        histogram.grid(axis='y', alpha=.2)
        density.grid(axis='x', alpha=.2)
    axes[0, 0].set_ylabel('Observed interval count')
    fig.suptitle('Native short-interval counts and sensitivity to omitting one unit', fontsize=13, weight='semibold')
    fig.legend(handles=[Patch(facecolor='#116d6d', label='Target gap (2.0–2.2 ms)'),
                        Line2D([], [], color='#58656c', marker='D', linestyle='none', label='All units'),
                        Line2D([], [], color='#58656c', linewidth=3, label='Range after omitting one unit')],
               loc='outside lower center', ncol=3, frameon=False)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    run_path = previous.SOURCE / 'manifest.json'
    report_path = previous.DIAGNOSTICS / 'summary.json'
    package = json.loads((previous.SOURCE / 'delivery_manifest.json').read_text())
    assert package['validation'] == 'PASS'
    for path in (run_path, report_path):
        assert digest(path) == package['artifact_sha256'][str(path.relative_to(ROOT))]
    run, report = (json.loads(path.read_text()) for path in (run_path, report_path))
    names = [name for pair in PAIRS for name in pair]
    recordings = {name: audit_recording(name) for name in names}
    scored = {(row['pair'], row['fold'], row['graph']): row for row in report['graphs']}
    by_recording = defaultdict(list)
    for filename, expected in sorted(run['case_files_sha256'].items()):
        path = previous.SOURCE / filename
        assert digest(path) == expected
        for name, fold in compare_fold(json.loads(path.read_text()), recordings, scored):
            by_recording[name].append(fold)
    assert set(by_recording) == set(recordings) and all(len(items) == 4 for items in by_recording.values())
    sessions = {name: dict({key: val for key, val in record.items() if key not in ('histogram', 'poststim_under_1ms')},
                           focal=summarize_recording(by_recording[name], record))
                for name, record in recordings.items()}
    totals = {key: sum(u[key] for session in sessions.values() for u in session['units'])
              for key in ('timestamps', 'before_trial_start', 'at_trial_end', 'after_trial_end',
                          'repeated_in_bounds_tick', 'unsorted_arrays')}
    OUT.mkdir(parents=True, exist_ok=True)
    figure = OUT / 'focal_timing_qc.png'
    render(sessions, figure)
    save_json(OUT / 'summary.json', dict(status='PASS', all_native_focal_histograms_identical_after_timestamp_mask=True,
              band_edges_in_native_ticks=BANDS, histogram_target_gap_ticks=TICKS.tolist(), timestamp_tick_hz=TICK_HZ,
              raw_timestamp_qc=totals, sessions=sessions, run_sha256=digest(run_path), scoring_sha256=digest(report_path),
              source_sha256=digest(Path(__file__)), figure_sha256=digest(figure), valid_time_window='[event 111, event 112)',
              endpoint='Target gap anchored at 50–100 ms after event 118, target ends before 250 ms, preceding gap <12 ms.',
              sub_1ms_flag='At least one ISI <1 ms with both endpoints in [0, 500) ms, in the same trial and unit.',
              scope='Timestamp integrity and sensitivity only. Potential short intervals and unit-omission results are '
                    'descriptive. Unit labels index sorted arrays and waveform isolation is not available in these exports.'))
    print(json.dumps(totals), flush=True)


if __name__ == '__main__':
    main()
