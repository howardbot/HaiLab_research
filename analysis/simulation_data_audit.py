"""Audit empirical targets for an explicitly hypothetical CIP/V3A simulation.

Run from any directory:
    python analysis/simulation_data_audit.py [--output-dir PATH]

All eight source MAT files are read through paired_area_followup.load. Recorded
unit entries are not asserted to be distinct neurons across days. First-spike
latency describes observed spikes in a specified window, not an evoked response
onset, conduction delay, or neuronal type. No-spike trials remain in probability
denominators, while latency quantiles are explicitly conditional on a spike.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import scipy
from scipy.io import whosmat

from paired_area_followup import PAIRS, ROOT, load, rates, units


DEFAULT_OUT = ROOT / "results" / "simulation_network" / "data_audit"
WINDOWS = {"baseline": (-.5, 0.), "stimulus": (0., .5)}
FIELD_CANDIDATES = re.compile(
    r"wave|template|spikewidth|spike_width|trough|cell.?type|neuron.?type|"
    r"excit|inhib|narrow|broad|isolation|refractory", re.IGNORECASE)


def write_table(path, rows):
    """Write a nonempty, consistently ordered list of descriptive records."""
    assert rows, path
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def finite_summary(values, prefix):
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]
    result = {prefix + "n_finite": int(len(valid))}
    result.update({prefix + key: (float(value) if len(valid) else None)
                   for key, value in zip(
                       ["min", "p25", "median", "p75", "max", "mean"],
                       [*np.quantile(valid, [0, .25, .5, .75, 1]), valid.mean()]
                       if len(valid) else [0.] * 6)})
    return result


def coverage(session, lo, hi):
    onset = session["ev"][118]
    return (np.isfinite(onset)
            & (onset + lo >= session["ev"][111] - 1e-9)
            & (onset + hi <= session["ev"][112] + 1e-9))


def first_spike_summary(session, unit_index, horizon):
    """Conditional latency quantiles and unconditional no-spike probability."""
    covered = coverage(session, 0., horizon)
    first = []
    for trial_index in np.flatnonzero(covered):
        onset = session["ev"][118][trial_index]
        spikes = session["spikes"][trial_index][unit_index]
        selected = spikes[(spikes >= onset) & (spikes < onset + horizon)]
        if len(selected):
            first.append(float((np.min(selected) - onset) * 1000))
    n_covered, n_spike = int(covered.sum()), len(first)
    prefix = f"first_spike_0_{round(horizon * 1000)}ms_"
    result = {prefix + "n_covered_trials": n_covered,
              prefix + "n_spike_trials": n_spike,
              prefix + "n_no_spike_trials": n_covered - n_spike,
              f"prob_no_spike_0_{round(horizon * 1000)}ms":
                  ((n_covered - n_spike) / n_covered if n_covered else None)}
    result.update(finite_summary(first, prefix + "conditional_latency_ms_"))
    assert n_spike + result[prefix + "n_no_spike_trials"] == n_covered
    return result


def audit_fields(session):
    """Inspect every trial's schema, including empty fields and array shapes."""
    trials = session["trials"]
    all_fields = sorted({field for trial in trials for field in trial._fieldnames})
    field_rows = {}
    for field in all_fields:
        values = [getattr(trial, field) for trial in trials if hasattr(trial, field)]
        arrays = [np.asarray(value) for value in values]
        field_rows[field] = {
            "n_trials_present": len(values),
            "n_trials_nonempty": sum(array.size > 0 for array in arrays),
            "python_types": sorted({type(value).__name__ for value in values}),
            "numpy_dtypes": sorted({str(array.dtype) for array in arrays}),
            "shapes": sorted({str(array.shape) for array in arrays}),
            "nested_struct_fields": sorted({nested
                for value in values if hasattr(value, "_fieldnames")
                for nested in value._fieldnames}),
        }
    candidates = [field for field in all_fields if FIELD_CANDIDATES.search(field)]
    known = {"UnitID", "EventT", "EID", "FixDistance", "slant", "tilt"}
    return {
        "matlab_variables": [{"name": name, "shape": list(shape), "class": kind}
                             for name, shape, kind in whosmat(ROOT / "data" / (session["name"] + ".mat"))],
        "n_trials": len(trials),
        "schema_invariant_across_trials": all(sorted(trial._fieldnames) == all_fields for trial in trials),
        "fields": field_rows,
        "waveform_or_cell_type_candidate_fields": candidates,
        "other_fields": [field for field in all_fields
                         if field not in known and not field.startswith("UnitT_TT")],
        "cell_type_assignment": "unavailable: exported spike timestamps do not identify neuronal type",
        "waveform_status": "no waveform/cell-type named fields found" if not candidates
                           else "candidate field names require manual interpretation",
    }


def marker_metadata(session, pair):
    """Describe raw220x export groups without asserting chronological order."""
    marker = []
    for trial in session["trials"]:
        ids = np.atleast_1d(trial.EID)
        hit = ids[(ids >= 2200) & (ids < 2500)]
        assert len(hit) == 1, "Expected one raw220x export marker per trial"
        marker.append(int(hit[0]))
    marker = np.asarray(marker)
    segment = np.cumsum(np.r_[True, np.diff(marker) != 0])
    all_conditions = np.unique(session["cond"], axis=0)
    blocks, condition_rows = [], []
    for block in np.unique(segment):
        take = segment == block
        indices = np.flatnonzero(take)
        conditions, counts = np.unique(session["cond"][take], axis=0, return_counts=True)
        base = dict(pair=pair, export_group=int(block), raw220x_code=int(marker[indices[0]]))
        blocks.append(dict(**base, first_stored_row=int(indices[0] + 1),
                           last_stored_row=int(indices[-1] + 1), n_trials=int(take.sum()),
                           n_unique_conditions=len(conditions), min_condition_repeats=int(counts.min()),
                           max_condition_repeats=int(counts.max()),
                           all_96_conditions_once=bool(len(conditions) == 96 and np.all(counts == 1)),
                           slant_values=";".join(map(str, np.unique(conditions[:, 0]))),
                           tilt_values=";".join(map(str, np.unique(conditions[:, 1]))),
                           FixDistance_values=";".join(map(str, np.unique(conditions[:, 2])))))
        for condition in all_conditions:
            count = int(np.count_nonzero(take & np.all(session["cond"] == condition, axis=1)))
            condition_rows.append(dict(**base, slant=float(condition[0]), tilt=float(condition[1]),
                                       FixDistance=float(condition[2]), count=count))
    assert sum(row["n_trials"] for row in blocks) == len(session["trials"])
    assert sum(row["count"] for row in condition_rows) == len(session["trials"])
    return blocks, condition_rows


def timing_audit(session, pair):
    ev = session["ev"]
    row = dict(pair=pair, file=session["name"], area=session["name"].split("_")[0],
               n_trials=len(session["trials"]), all_event111_zero=bool(np.all(ev[111] == 0)))
    for code in [111, 112, 118, 120, 190]:
        counts = [int(np.count_nonzero(np.atleast_1d(trial.EID) == code)) for trial in session["trials"]]
        row[f"EID{code}_n_present_trials"] = int(np.count_nonzero(counts))
        row[f"EID{code}_n_repeated_trials"] = int(np.count_nonzero(np.asarray(counts) > 1))
    for later, earlier in [(118, 111), (120, 118), (190, 120), (112, 111)]:
        row.update(finite_summary((ev[later] - ev[earlier]) * 1000,
                                  f"event{later}_minus{earlier}_ms_"))
    row["absolute_clock_available"] = False
    row["interpretation"] = "event-marker intervals; 120 compound task transition; no choice/correctness inference"
    return row


def run(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_rows, tetrode_rows, unit_rows, timing_rows, block_rows, condition_rows = [], [], [], [], [], []
    fields, hashes = {}, {}
    for first, second in PAIRS:
        sessions = [load(first), load(second)]
        a, b = sessions
        pair = first + "/" + second
        assert np.array_equal(a["cond"], b["cond"])
        assert len(a["trials"]) == len(b["trials"])
        exact_matches = sum(np.array_equal(x.EID, y.EID) and np.array_equal(x.EventT, y.EventT)
                            for x, y in zip(a["trials"], b["trials"]))
        assert exact_matches == len(a["trials"])
        conditions, repeats = np.unique(a["cond"], axis=0, return_counts=True)
        blocks, block_conditions = marker_metadata(a, pair)
        block_rows.extend(blocks)
        condition_rows.extend(block_conditions)
        pair_rows.append(dict(pair=pair, CIP=first, V3A=second, n_trials=len(a["trials"]),
                              n_CIP_unit_entries=len(a["labels"]), n_V3A_unit_entries=len(b["labels"]),
                              n_total_unit_entries=len(a["labels"]) + len(b["labels"]),
                              n_exact_event_matches=exact_matches, n_conditions=len(conditions),
                              min_condition_repeats=int(repeats.min()), max_condition_repeats=int(repeats.max()),
                              n_export_groups=len(blocks),
                              n_complete_96condition_groups=sum(row["n_unique_conditions"] == 96 for row in blocks),
                              n_96conditions_once_groups=sum(row["all_96_conditions_once"] for row in blocks),
                              independent_unique_neurons_confirmed=False))
        for session in sessions:
            name = session["name"]
            area = name.split("_")[0]
            hashes[name] = session["sha256"]
            fields[name] = audit_fields(session)
            timing_rows.append(timing_audit(session, pair))
            windows = {key: rates(session, 118, lo, hi) for key, (lo, hi) in WINDOWS.items()}
            for key, values in windows.items():
                np.testing.assert_array_equal(np.all(np.isfinite(values), axis=1), coverage(session, *WINDOWS[key]))
            for tt in range(1, 9):
                field = f"UnitT_TT{tt}"
                counts = [len(units(getattr(trial, field))) if hasattr(trial, field) else 0
                          for trial in session["trials"]]
                assert len(set(counts)) == 1
                tetrode_rows.append(dict(pair=pair, file=name, area=area, tetrode=f"TT{tt}",
                                         exported_field_present=bool(counts[0]),
                                         n_unit_entries=counts[0], n_trials=len(counts),
                                         unit_layout_invariant=True))
            for index, label in enumerate(session["labels"]):
                row = dict(pair=pair, file=name, area=area, unit=label, tetrode=label.split("_")[0],
                           unit_index_zero_based=index, n_trials=len(session["trials"]))
                for key, values in windows.items():
                    valid = np.isfinite(values[:, index])
                    row[key + "_n_covered_trials"] = int(valid.sum())
                    row[key + "_hz"] = float(values[valid, index].mean()) if valid.any() else None
                    row[key + "_trial_rate_sd_hz"] = float(values[valid, index].std()) if valid.any() else None
                row["stimulus_minus_baseline_hz"] = (row["stimulus_hz"] - row["baseline_hz"]
                                                        if row["stimulus_hz"] is not None and row["baseline_hz"] is not None
                                                        else None)
                row.update(first_spike_summary(session, index, .2))
                row.update(first_spike_summary(session, index, .5))
                row["neuronal_type"] = "unknown"
                unit_rows.append(row)
    assert len(unit_rows) == sum(row["n_unit_entries"] for row in tetrode_rows)
    assert len(unit_rows) == sum(row["n_total_unit_entries"] for row in pair_rows)
    tables = {"pair_counts.csv": pair_rows, "unit_counts_by_tetrode.csv": tetrode_rows,
              "unit_targets.csv": unit_rows, "event_timing.csv": timing_rows,
              "export_blocks.csv": block_rows, "block_condition_counts.csv": condition_rows}
    for name, rows in tables.items():
        write_table(output_dir / name, rows)
    (output_dir / "fields_audit.json").write_text(json.dumps(fields, indent=2, allow_nan=False) + "\n")
    manifest = dict(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashes,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        loader_sha256=hashlib.sha256((ROOT / "analysis" / "paired_area_followup.py").read_bytes()).hexdigest(),
        numpy_version=np.__version__, scipy_version=scipy.__version__,
        file_count=len(hashes), pair_count=len(pair_rows), unit_entry_count=len(unit_rows),
        area_unit_entry_counts={area: sum(row["area"] == area for row in unit_rows) for area in ["CIP", "V3A"]},
        windows_seconds_relative_to_event118={key: list(value) for key, value in WINDOWS.items()},
        spike_window_convention="half-open [start,end); negative/out-of-window timestamps do not contribute",
        first_spike_definition="minimum timestamp in [EID118,EID118+horizon), minus EID118; quantiles conditional on a spike",
        no_spike_probability_definition="zero-spike trials / all trials with complete horizon coverage; no-spike trials are retained",
        rate_definition="mean trial counts/window duration over completely covered trials; no-spike trials included",
        export_block_definition="contiguous changes of the unique raw event code in [2200,2500); stored order is not a verified absolute clock",
        cell_type_status="unknown; no physiological type inferred from spike timing or tetrode position",
        output_row_counts={name: len(rows) for name, rows in tables.items()},
        checks={"paired_events_exactly_match": True, "tetrode_layout_invariant": True,
                "unit_counts_conserved": True, "rate_coverage_matches_loader": True,
                "no_spike_denominators_conserved": True, "block_condition_counts_conserved": True},
        limitations=["One animal; recorded unit entries may overlap across recording days",
                     "First observed spike is not stimulus-response onset or a feedforward/feedback delay",
                     "No waveform, neuronal-type, or synaptic connectivity target is inferred",
                     "Event times are trial-relative; no intertrial interval or actual session duration is recovered"])
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output_dir": str(output_dir.resolve()), "pair_counts": pair_rows,
                      "unit_entry_count": len(unit_rows), "area_unit_entry_counts": manifest["area_unit_entry_counts"],
                      "checks": manifest["checks"]}, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    run(args.output_dir)


if __name__ == "__main__":
    main()
