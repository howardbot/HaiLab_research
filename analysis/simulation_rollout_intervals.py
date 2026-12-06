"""Describe completed within-trial intervals on the common 1 ms future grid."""
import hashlib
import json
from pathlib import Path

import numpy as np

from paired_area_followup import PAIRS, ROOT
from two_area_spiking import write_table

BASE = ROOT / "results/simulation_network"
EDGES = np.array([2, 3, 5, 10, 20])
LABELS = ("1", "2", "3–4", "5–9", "10–19", "20+")


def intervals(counts, weights):
    totals = np.zeros(len(EDGES) + 1)
    for row, weight in zip(counts, weights):
        for unit in range(row.shape[1]):
            occupied = np.flatnonzero(row[:, unit])
            gaps = np.diff(occupied)
            totals += weight * np.bincount(np.searchsorted(EDGES, gaps, side="right"), minlength=len(totals))
    return totals


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    entries, totals, hashes = [], {}, {}
    for names in PAIRS:
        pair = "/".join(names)
        pooled = {key: np.zeros(len(LABELS)) for key in ("recording", "state_only", "stabilized", "undamped")}
        for fold in range(4):
            filename = f'{"_".join(names)}_fold{fold}_fit.npz'
            stable_path = BASE / "stable_rollout" / filename
            parent_path = BASE / "autoregressive_rollout" / filename
            hashes[str(stable_path.relative_to(ROOT))] = sha(stable_path)
            hashes[str(parent_path.relative_to(ROOT))] = sha(parent_path)
            with np.load(stable_path) as stable, np.load(parent_path) as parent:
                actual = stable["actual_future_counts"]
                np.testing.assert_array_equal(actual, parent["actual_future_counts"])
                weight = stable["weights"]
                pooled["recording"] += intervals(actual, weight)
                for key, values in (("state_only", parent["state_only_counts"]),
                                    ("undamped", parent["autoregressive_counts"]),
                                    ("stabilized", stable["selected_counts"])):
                    for realization in values:
                        pooled[key] += intervals(realization, weight / len(values))
        for key, counts in pooled.items():
            totals.setdefault(key, np.zeros_like(counts))
            totals[key] += counts
            entries.extend(dict(pair=pair, model=key, interval_ms=label, weighted_intervals=value,
                                fraction=value / counts.sum()) for label, value in zip(LABELS, counts))
    for key, counts in totals.items():
        entries.extend(dict(pair="all", model=key, interval_ms=label, weighted_intervals=value,
                            fraction=value / counts.sum()) for label, value in zip(LABELS, counts))
    out = BASE / "stable_rollout"
    write_table(out / "isi_diagnostic.csv", entries)
    manifest = dict(script_sha256=sha(Path(__file__)), input_sha256=hashes, window_ms=[200, 500],
                    design="Descriptive completed within-trial, within-unit integer1ms-bin intervals. "
                           "No interval crosses the score-window boundary; no model choice uses this diagnostic.")
    (out / "isi_diagnostic_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
