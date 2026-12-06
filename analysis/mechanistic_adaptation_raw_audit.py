"""Rebuild adaptation fit reference counts directly from the eight raw MATs.

This diagnostic does not call the fitting branch's loaders, binning or targets.
It checks trial selection, condition/group labels, duplicate weights and all
saved real TRAIN/TEST arrays. It never changes simulations or their parameters.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/simulation_network/mechanistic_lif_adaptation"
PAIRS = (("CIP_1", "V3A_3"), ("CIP_2", "V3A_2"),
         ("CIP_3", "V3A_1"), ("CIP_4", "V3A_4"))
FOLDS = ((0, 4), (1, 5), (2, 6), (3, 7))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unit_columns(value):
    if isinstance(value, np.ndarray) and value.dtype == object:
        return [np.asarray(column, float).ravel() for column in value]
    values = np.asarray(value, float)
    return ([values[:, column] for column in range(values.shape[1])]
            if values.ndim == 2 else [values.ravel()])


def raw_pair(names):
    all_counts, labels, source_hashes, areas = [], [], {}, []
    reference = None
    max_clock_error = 0.
    for area_index, name in enumerate(names):
        path = ROOT / "data" / f"{name}.mat"
        source_hashes[name] = sha(path)
        trials = np.atleast_1d(loadmat(path, squeeze_me=True, struct_as_record=False)["TInfo_new"])
        fields = sorted(field for field in trials[0]._fieldnames if field.startswith("UnitT_TT"))
        unit_labels = [name + ":" + field.removeprefix("UnitT_") + f"_u{unit}"
                       for field in fields for unit in range(len(unit_columns(getattr(trials[0], field))))]
        conditions = np.array([(float(t.slant), float(t.tilt), float(t.FixDistance)) for t in trials])
        _, condition_ids = np.unique(conditions, axis=0, return_inverse=True)
        groups, onsets = [], []
        for trial in trials:
            ids, event_times = np.atleast_1d(trial.EID), np.atleast_1d(trial.EventT)
            markers = ids[(ids >= 2200) & (ids < 2500)]
            assert len(markers) == 1
            groups.append(int(markers[0]) - 2201)
            onsets.append(float(np.min(event_times[ids == 118])))
        groups, onsets = np.asarray(groups), np.asarray(onsets)
        rows = np.flatnonzero((groups >= 0) & (groups < 8))
        design = (conditions, condition_ids, groups, onsets, rows)
        if reference is None:
            reference = design
        else:
            for left, right in zip(reference, design):
                np.testing.assert_array_equal(left, right)
        counts = np.zeros((len(rows), 150, len(unit_labels)), dtype=np.int16)
        for index, row in enumerate(rows):
            trial = trials[row]
            spikes = [column for field in fields for column in unit_columns(getattr(trial, field))]
            assert len(spikes) == len(unit_labels)
            for unit, timestamps in enumerate(spikes):
                fractional = (timestamps - onsets[row]) * 30000
                ticks = np.rint(fractional).astype(np.int64)
                max_clock_error = max(max_clock_error, float(np.max(abs(fractional - ticks), initial=0.)))
                ticks = ticks[(ticks >= -7500) & (ticks < 15000)]
                counts[index, :, unit] = np.histogram(ticks, bins=np.arange(-7500, 15001, 150))[0]
        all_counts.append(counts)
        labels.extend(unit_labels)
        areas.extend([area_index] * len(unit_labels))
    conditions, condition_ids, groups, onsets, rows = reference
    condition_ids, groups = condition_ids[rows], groups[rows]
    weights = np.zeros(len(rows))
    for group in range(8):
        for condition in range(96):
            mask = (groups == group) & (condition_ids == condition)
            assert mask.any()
            weights[mask] = 1. / mask.sum()
    assert max_clock_error < 1e-4
    np.testing.assert_allclose(weights.sum(), 768.)
    return dict(counts=np.concatenate(all_counts, axis=2), labels=np.asarray(labels),
                area=np.asarray(areas), rows=rows, condition=condition_ids, group=groups,
                weights=weights, source_hashes=source_hashes, max_clock_error=max_clock_error)


def audit(path, data):
    with np.load(path) as saved:
        fold = int(saved["fold"])
        test = np.isin(data["group"], FOLDS[fold])
        train = ~test
        for prefix, mask in (("real", test), ("real_train", train)):
            np.testing.assert_array_equal(saved[prefix + "_conditions"], data["condition"][mask])
            np.testing.assert_array_equal(saved[prefix + "_groups"], data["group"][mask])
            np.testing.assert_array_equal(saved[prefix + "_weights"], data["weights"][mask])
        for key, mask in (("train_rows", train), ("test_rows", test)):
            np.testing.assert_array_equal(saved[key], data["rows"][mask])
        np.testing.assert_array_equal(saved["area"], data["area"])
        np.testing.assert_array_equal(saved["unit_labels"], data["labels"])
        np.testing.assert_array_equal(saved["real_counts5ms"], data["counts"][test])
        ten_ms = data["counts"].reshape(len(data["rows"]), 75, 2, len(data["area"])).sum(axis=2)
        np.testing.assert_array_equal(saved["real_train_counts"], ten_ms[train])
        train_means = np.average(ten_ms[train], axis=0, weights=data["weights"][train])
        rates = []
        for window, duration in ((slice(0, 25), .25), (slice(25, 75), .5)):
            rates.extend(train_means[window][:, data["area"] == area].sum(axis=0).mean() / duration
                         for area in (0, 1))
        np.testing.assert_allclose(saved["target_training_rates"], rates, atol=1e-10)
        early = [train_means[30:40][:, data["area"] == area].sum(axis=0).mean() / .1 for area in (0, 1)]
        late = [train_means[45:75][:, data["area"] == area].sum(axis=0).mean() / .3 for area in (0, 1)]
        np.testing.assert_allclose(saved["target_training_contrast"],
                                   (np.array(early) - late) / np.maximum(rates[2:], 5.), atol=1e-10)
        mean_test = np.average(ten_ms[test], axis=0, weights=data["weights"][test]) / .01
        curve = np.stack([mean_test[:, data["area"] == area].mean(axis=1) for area in (0, 1)], axis=1)
        np.testing.assert_allclose(saved["real_area_psth_hz"], curve, atol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-available", action="store_true")
    args = parser.parse_args()
    paths = sorted(OUT.glob("*_fit.npz"))
    if not args.check_available and len(paths) != 96:
        raise AssertionError("Completed96 fit files are required")
    inputs, checks, raw_hashes = {}, [], {}
    for names in PAIRS:
        relevant = [path for path in paths if path.name.startswith("_".join(names) + "_")]
        if not relevant:
            continue
        data = raw_pair(names)
        raw_hashes.update(data["source_hashes"])
        for path in relevant:
            digest = sha(path)
            audit(path, data)
            inputs[str(path.relative_to(ROOT))] = digest
        checks.append(dict(pair="/".join(names), fits=len(relevant), units=len(data["area"]),
                           raw_trials_retained=len(data["rows"]), max_clock_error_ticks=data["max_clock_error"]))
    if not args.check_available:
        parent = json.loads((OUT / "manifest.json").read_text())
        assert parent["mat_sha256"] == raw_hashes
        for path in paths:
            assert parent["output_fit_sha256"][path.name] == inputs[str(path.relative_to(ROOT))]
        inputs[str((OUT / "manifest.json").relative_to(ROOT))] = sha(OUT / "manifest.json")
    result = dict(status="partial_checks_passed" if args.check_available else "complete", fits_checked=len(paths),
                  script_sha256=sha(__file__), input_sha256=inputs, mat_sha256=raw_hashes, checks=checks,
                  scope="Independent rawMAT reconstruction; exact30kHz,halfopen5ms windows; allTRAIN10ms/TEST5ms counts,labels,duplicateweights,foldrows,meanrate/contrast targets andrealPSTHs. No simulated parameter selection.")
    name = "raw_data_audit_partial.json" if args.check_available else "raw_data_audit.json"
    (OUT / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status=result["status"], fits_checked=len(paths), pairs=len(checks))))


if __name__ == "__main__":
    main()
