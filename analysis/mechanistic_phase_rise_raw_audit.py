"""Independent raw MAT reference checks for the joint phase/rise adaptive LIF fits."""
import json
from pathlib import Path

import numpy as np

from mechanistic_adaptation_raw_audit import ROOT, PAIRS, FOLDS, raw_pair, sha

OUT = ROOT / "results/simulation_network/mechanistic_lif_phase_rise"


def main():
    paths = sorted(OUT.glob("*_fit.npz"))
    if len(paths) != 16:
        raise AssertionError("All16 local_only fits required")
    manifest = json.loads((OUT / "manifest.json").read_text())
    inputs, sources, checked = {}, {}, []
    for names in PAIRS:
        data = raw_pair(names)
        sources.update(data["source_hashes"])
        ten_ms = data["counts"].reshape(len(data["rows"]), 75, 2, len(data["area"])).sum(2)
        relevant = [path for path in paths if path.name.startswith("_".join(names) + "_")]
        assert len(relevant) == 4
        for path in relevant:
            inputs[str(path.relative_to(ROOT))] = sha(path)
            assert manifest["output_fit_sha256"][path.name] == sha(path)
            with np.load(path) as saved:
                test = np.isin(data["group"], FOLDS[int(saved["fold"])])
                train = ~test
                assert str(saved["family"]) == "local_only"
                for key in ("area",):
                    np.testing.assert_array_equal(saved[key], data[key])
                np.testing.assert_array_equal(saved["unit_labels"], data["labels"])
                np.testing.assert_array_equal(saved["train_rows"], data["rows"][train])
                np.testing.assert_array_equal(saved["test_rows"], data["rows"][test])
                np.testing.assert_array_equal(saved["real_counts5ms"], data["counts"][test])
                np.testing.assert_array_equal(saved["real_train_counts"], ten_ms[train])
                for prefix, mask in (("real", test), ("real_train", train)):
                    for suffix, key in (("conditions", "condition"), ("groups", "group"), ("weights", "weights")):
                        np.testing.assert_array_equal(saved[f"{prefix}_{suffix}"], data[key][mask])
                mean = np.average(ten_ms[train], axis=0, weights=data["weights"][train])
                moments = []
                for left, right, duration in ((0, 25, .25), (28, 30, .02), (30, 35, .05), (35, 45, .1), (45, 75, .3)):
                    moments.extend(mean[left:right][:, data["area"] == a].sum(axis=0).mean() / duration for a in (0, 1))
                np.testing.assert_allclose(saved["target_training_moments"], moments, atol=1e-10)
                expected = np.average(ten_ms[test], axis=0, weights=data["weights"][test]) / .01
                expected = np.stack([expected[:, data["area"] == a].mean(axis=1) for a in (0, 1)], axis=1)
                np.testing.assert_allclose(saved["real_area_psth_hz"], expected, atol=1e-10)
        checked.append(dict(pair="/".join(names), fits=4, units=len(data["area"]), raw_rows=len(data["rows"]),
                            max_clock_error_ticks=data["max_clock_error"]))
    assert manifest["mat_sha256"] == sources
    dependencies = [Path(__file__).with_name("mechanistic_adaptation_raw_audit.py"), OUT / "manifest.json"]
    inputs.update({str(path.relative_to(ROOT)): sha(path) for path in dependencies})
    result = dict(status="complete", fits_checked=16, script_sha256=sha(__file__), input_sha256=inputs,
        mat_sha256=sources, checks=checked,
        scope="Independent rawloadmat exact30kHz5ms/10ms reference arrays,folds,condition/group labels,duplicateweights,tenTRAINwindow targets including30–50ms onset andrealheldoutPSTHs. No fitting code called.")
    (OUT / "raw_data_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status="complete", fits_checked=16)))


if __name__ == "__main__":
    main()
