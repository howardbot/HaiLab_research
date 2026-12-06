"""Restricted synthetic-family recovery after frozen autonomous LIF calibration.

The classifier reads only simulated count arrays and their synthetic design.
It does not read real held-out neural data. Main-fit completion and all cached
source/output hashes are required before running this companion analysis.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import mechanistic_lif as lif
import simulation_statistics as statistics


ROOT = lif.ROOT
FIT_DIR = ROOT / "results" / "simulation_network" / "mechanistic_lif_fit"
OUT = ROOT / "results" / "mechanistic_lif_recovery"
FAMILIES = tuple(lif.FAMILIES)
PAIRS = (("CIP_1", "V3A_3"), ("CIP_2", "V3A_2"),
         ("CIP_3", "V3A_1"), ("CIP_4", "V3A_4"))
GROUP_POSITION_PAIRS = ((0, 3), (1, 4), (2, 5))
LAG_BINS = (-2, -1, 0, 1, 2)
PRE_BINS = 25
POST_BINS = 50
STD_FLOOR = 1e-6
VARIANCE_EPSILON = 1e-12
FEATURE_NAMES = (
    "cip_median_adjusted_fano", "v3a_median_adjusted_fano",
    "cip_population_variance_per_mean_unit_count",
    "v3a_population_variance_per_mean_unit_count", "cross_count_correlation",
    "residual_lag_minus20ms", "residual_lag_minus10ms", "residual_lag_zero",
    "residual_lag_plus10ms", "residual_lag_plus20ms",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def correlation(left, right):
    """Correlation of matched entries; degenerate variance stays undefined."""
    left, right = np.asarray(left).ravel(), np.asarray(right).ravel()
    left = left - left.mean()
    right = right - right.mean()
    first, second = float(left @ left), float(right @ right)
    if first <= VARIANCE_EPSILON or second <= VARIANCE_EPSILON:
        return np.nan
    return float(np.clip((left @ right) / np.sqrt(first * second), -1., 1.))


def extract_features(counts, conditions, groups, weights, area):
    """Ten normalized features after the same cell/condition/group operator.

    Positive lag compares CIP(t) with V3A(t+lag), hence CIP leads V3A.
    Each trial remains separate when forming lag pairs; no pair crosses trials.
    """
    counts = np.asarray(counts)
    area = np.asarray(area)
    if counts.ndim != 3 or counts.shape[1] != PRE_BINS + POST_BINS:
        raise ValueError("Expected trial x75ten-msbins xunit count array")
    if area.shape != (counts.shape[2],) or not np.array_equal(np.unique(area), [0, 1]):
        raise ValueError("Need nonempty CIP=0 and V3A=1 unit populations")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("Counts must be finite and nonnegative")
    post = counts[:, PRE_BINS:]
    cells, condition, group, cell_weights = statistics.collapse_group_condition_cells(
        post.reshape(len(post), -1), conditions, groups, weights)
    ncondition, ngroup = len(np.unique(condition)), len(np.unique(group))
    if ncondition < 2 or ngroup < 2 or len(cells) != ncondition * ngroup:
        raise ValueError("Features require complete condition by group cells")
    dof = (ncondition - 1) * (ngroup - 1)
    residual = statistics.condition_group_residuals(cells, condition, group, cell_weights)
    cells = cells.reshape(len(cells), POST_BINS, len(area))
    residual = residual.reshape(len(cells), POST_BINS, len(area))
    totals = cells.sum(axis=1)
    total_residual = residual.sum(axis=1)
    mean_unit = totals.mean(axis=0)
    unit_variance = np.sum(total_residual**2, axis=0) / dof
    fano = np.divide(unit_variance, mean_unit,
                     out=np.full_like(mean_unit, np.nan), where=mean_unit > 0)
    population = np.stack([residual[:, :, area == a].mean(axis=2) for a in (0, 1)], axis=2)
    population_total = np.column_stack([total_residual[:, area == a].mean(axis=1) for a in (0, 1)])
    population_covariance = population_total.T @ population_total / dof
    vector = [float(np.median(fano[area == a])) for a in (0, 1)]
    vector.extend(float(population_covariance[a, a] / mean_unit[area == a].mean())
                  if mean_unit[area == a].mean() > 0 else np.nan for a in (0, 1))
    vector.append(correlation(population_total[:, 0], population_total[:, 1]))
    for lag in LAG_BINS:
        if lag < 0:
            left, right = population[:, -lag:, 0], population[:, :lag, 1]
        elif lag > 0:
            left, right = population[:, :-lag, 0], population[:, lag:, 1]
        else:
            left, right = population[:, :, 0], population[:, :, 1]
        vector.append(correlation(left, right))
    vector = np.asarray(vector)
    reasons = []
    if np.any(mean_unit <= 0):
        reasons.append("silent_unit_undefined_fano")
    if np.any(~np.isfinite(fano)):
        reasons.append("nonfinite_unit_fano")
    reasons.extend("undefined_" + name for name, value in zip(FEATURE_NAMES, vector)
                   if not np.isfinite(value))
    return dict(features=vector, valid=not reasons, invalid_reason=";".join(reasons),
                n_cells=len(cells), n_conditions=ncondition, n_groups=ngroup,
                n_silent_units=int(np.sum(mean_unit <= 0)))


def fit_classifier(features, labels, valid):
    """Fixed nearest centroids; invalid rows remain explicitly accounted for."""
    features, labels, valid = np.asarray(features), np.asarray(labels), np.asarray(valid, bool)
    valid = valid & np.all(np.isfinite(features), axis=1)
    mean = features[valid].mean(axis=0) if valid.any() else np.zeros(len(FEATURE_NAMES))
    sd = features[valid].std(axis=0) if valid.any() else np.ones(len(FEATURE_NAMES))
    sd = np.maximum(sd, STD_FLOOR)
    centroids = np.full((len(FAMILIES), len(FEATURE_NAMES)), np.nan)
    count = np.zeros(len(FAMILIES), int)
    for family in range(len(FAMILIES)):
        selected = valid & (labels == family)
        count[family] = int(selected.sum())
        if selected.any():
            centroids[family] = ((features[selected] - mean) / sd).mean(axis=0)
    return dict(mean=mean, sd=sd, centroids=centroids, valid_training_count=count,
                supported=count > 0, all_training_valid=bool(valid.all()),
                class_training_complete=count == 6)


def predict_classifier(fitted, features, valid):
    distances = np.full(len(FAMILIES), np.inf)
    if not valid or not np.all(np.isfinite(features)) or not fitted["supported"].any():
        return -1, distances
    standardized = (features - fitted["mean"]) / fitted["sd"]
    supported = fitted["supported"]
    distances[supported] = np.sum((fitted["centroids"][supported] - standardized)**2, axis=1)
    return int(np.argmin(distances)), distances  # Fixed FAMILIES order breaks ties.


def load_simulated_inputs(path):
    """Deliberately access synthetic fields only; real neural fields are ignored."""
    with np.load(path) as source:
        return {key: source[key].copy() for key in (
            "sim_train_counts", "sim_train_conditions", "sim_train_groups", "sim_train_weights",
            "sim_counts5ms", "sim_conditions", "sim_groups", "sim_weights", "area")}


def training_examples(source):
    groups = np.unique(source["sim_train_groups"])
    counts = source["sim_train_counts"]
    if counts.shape[0] != 2 or len(groups) != 6 or counts.shape[1] != 576:
        raise ValueError("Expected two graphs of96x6 training trials")
    for graph in range(2):
        for example, positions in enumerate(GROUP_POSITION_PAIRS):
            selected_groups = groups[list(positions)]
            selected = np.isin(source["sim_train_groups"], selected_groups)
            condition = source["sim_train_conditions"][selected]
            unique, number = np.unique(condition, return_counts=True)
            if not np.array_equal(unique, np.arange(96)) or not np.all(number == 2):
                raise ValueError("Each training example must have96conditions twice")
            yield graph, example, selected_groups, selected


def metric_rows(predictions, level, pair="", fold=""):
    cases = len(predictions)
    accuracy = sum(row["correct"] for row in predictions) / cases
    recalls = []
    for family in FAMILIES:
        selected = [row for row in predictions if row["true_family"] == family]
        recalls.append(sum(row["correct"] for row in selected) / len(selected))
    return dict(level=level, pair=pair, fold=fold, n_cases=cases,
                n_correct=sum(row["correct"] for row in predictions), accuracy=accuracy,
                macro_accuracy=float(np.mean(recalls)), chance_benchmark=1 / len(FAMILIES),
                n_unclassified=sum(row["predicted_family"] == "unclassified" for row in predictions),
                n_unsupported_true_class=sum(not row["true_class_supported"] for row in predictions),
                all_training_valid=all(row["all_training_valid"] for row in predictions))


def checks():
    # Training-only standardization and deterministic ties; no test values fit it.
    feature = np.repeat(np.arange(6)[:, None], len(FEATURE_NAMES), axis=1).astype(float)
    fitted = fit_classifier(feature, np.arange(6), np.ones(6, bool))
    before = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in fitted.items()}
    predict_classifier(fitted, np.full(len(FEATURE_NAMES), 1e9), True)
    for key in fitted:
        if isinstance(fitted[key], np.ndarray):
            np.testing.assert_array_equal(fitted[key], before[key])
    assert predict_classifier(fitted, feature[2], False)[0] == -1
    identical = fit_classifier(np.ones((6, len(FEATURE_NAMES))), np.arange(6), np.ones(6, bool))
    assert predict_classifier(identical, np.ones(len(FEATURE_NAMES)), True)[0] == 0
    assert np.all(identical["sd"] >= STD_FLOOR)
    # A known unambiguous centroid and an unsupported class remain explicit.
    assert predict_classifier(fitted, feature[4], True)[0] == 4
    partial = fit_classifier(feature, np.arange(6), np.array([True, True, True, True, True, False]))
    assert not partial["supported"][5] and partial["valid_training_count"][5] == 0
    assert predict_classifier(partial, feature[5], True)[0] != 5
    # A one-bin CIP lead identifies positive lag without joining trials.
    rng = np.random.default_rng(504)
    condition = np.tile(np.arange(6), 3)
    group = np.repeat(np.arange(3), 6)
    raw = rng.normal(size=(3, 6, 50))
    residual = raw - raw.mean(0, keepdims=True) - raw.mean(1, keepdims=True) + raw.mean((0, 1), keepdims=True)
    shifted = np.zeros_like(residual)
    shifted[:, :, 1:] = residual[:, :, :-1]
    counts = np.zeros((18, 75, 4))
    counts[:, 25:, :2] = 20 + residual.reshape(18, 50, 1)
    counts[:, 25:, 2:] = 20 + shifted.reshape(18, 50, 1)
    lag = extract_features(counts, condition, group, np.ones(18), np.array([0, 0, 1, 1]))
    assert lag["valid"]
    assert np.argmax(lag["features"][5:]) == LAG_BINS.index(1)
    np.testing.assert_allclose(lag["features"][8], 1., atol=1e-12)
    # A silent population is unclassifiable rather than a zero-correlation case.
    condition = np.tile(np.arange(4), 2)
    group = np.repeat(np.arange(2), 4)
    silent = extract_features(np.zeros((8, 75, 4)), condition, group, np.ones(8), np.array([0, 0, 1, 1]))
    assert not silent["valid"] and np.any(~np.isfinite(silent["features"]))
    # Real fields cannot influence feature input extraction.
    import tempfile
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "fixture.npz"
        synthetic = dict(sim_train_counts=np.zeros((2, 576, 75, 4)), sim_train_conditions=np.tile(np.arange(96), 6),
                         sim_train_groups=np.repeat(np.arange(6), 96), sim_train_weights=np.ones(576),
                         sim_counts5ms=np.zeros((2, 192, 150, 4)), sim_conditions=np.tile(np.arange(96), 2),
                         sim_groups=np.repeat(np.arange(2), 96), sim_weights=np.ones(192), area=np.array([0, 0, 1, 1]))
        np.savez(path, **synthetic, real_counts5ms=np.ones((1, 1, 1)))
        first = load_simulated_inputs(path)
        np.savez(path, **synthetic, real_counts5ms=np.full((1, 1, 1), np.nan))
        second = load_simulated_inputs(path)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-dir", type=Path, default=FIT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    manifest_path = args.fit_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("The main LIF fit must finish and write its manifest before recovery runs")
    ancestor = json.loads(manifest_path.read_text())
    if ancestor["rows"]["fit_files"] != 96 or len(ancestor["output_fit_sha256"]) != 96:
        raise ValueError("A complete96-fit main manifest is required")
    if tuple(ancestor["families"]) != FAMILIES:
        raise ValueError("The fixed six-family order differs from the main fit")
    paths = [manifest_path, Path(lif.__file__), Path(statistics.__file__), Path(__file__)]
    paths.extend(Path(path) for path in ancestor["input_sha256"])
    paths.extend(args.fit_dir / name for name in ancestor["output_fit_sha256"])
    hashes = {str(path): sha(path) for path in dict.fromkeys(paths)}
    for path, digest in ancestor["input_sha256"].items():
        if hashes[path] != digest:
            raise AssertionError("A main-fit input source or protocol changed")
    for filename, digest in ancestor["output_fit_sha256"].items():
        if hashes[str(args.fit_dir / filename)] != digest:
            raise AssertionError("A main-fit cached output differs from its final manifest")
    checks()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    features, predictions, prototypes, calibration_fallbacks = [], [], [], []
    for names in PAIRS:
        pair, tag = "/".join(names), "_".join(names)
        for fold in range(4):
            train_features, train_labels, train_valid = [], [], []
            test_features = []
            for family_index, family in enumerate(FAMILIES):
                path = args.fit_dir / f"{tag}_fold{fold}_{family}_fit.npz"
                source = load_simulated_inputs(path)
                # A training calibration-status scalar is provenance only. It
                # never enters a feature, scaler, centroid, or prediction.
                with np.load(path) as parent_metadata:
                    if bool(parent_metadata["no_eligible_candidate"]):
                        calibration_fallbacks.append(dict(pair=pair, fold=fold, family=family))
                for graph, example, groups, selected in training_examples(source):
                    result = extract_features(source["sim_train_counts"][graph, selected],
                        source["sim_train_conditions"][selected], source["sim_train_groups"][selected],
                        source["sim_train_weights"][selected], source["area"])
                    train_features.append(result["features"])
                    train_labels.append(family_index)
                    train_valid.append(result["valid"])
                    features.append(dict(split="train", pair=pair, fold=fold, family=family,
                        graph_index=graph, example=example, groups=";".join(map(str, groups)),
                        **{key: value for key, value in result.items() if key != "features"},
                        **dict(zip(FEATURE_NAMES, result["features"]))))
                fine = source["sim_counts5ms"]
                if fine.shape[:3] != (2, 192, 150):
                    raise ValueError("Expected two fresh test graphs of192 trials in5ms bins")
                coarse = fine.reshape(2, 192, 75, 2, fine.shape[-1]).sum(axis=3)
                for graph in range(2):
                    result = extract_features(coarse[graph], source["sim_conditions"], source["sim_groups"],
                                              source["sim_weights"], source["area"])
                    test_features.append((family_index, family, graph, result))
                    features.append(dict(split="test", pair=pair, fold=fold, family=family,
                        graph_index=graph, example=0, groups=";".join(map(str, np.unique(source["sim_groups"]))),
                        **{key: value for key, value in result.items() if key != "features"},
                        **dict(zip(FEATURE_NAMES, result["features"]))))
            fitted = fit_classifier(train_features, train_labels, train_valid)
            prototype_name = f"{tag}_fold{fold}_classifier.npz"
            np.savez_compressed(args.output_dir / prototype_name, **fitted,
                feature_names=np.asarray(FEATURE_NAMES), families=np.asarray(FAMILIES),
                training_features=np.asarray(train_features), training_labels=np.asarray(train_labels),
                training_valid=np.asarray(train_valid), parent_manifest_sha256=hashes[str(manifest_path)])
            prototypes.append(dict(file=prototype_name, sha256=sha(args.output_dir / prototype_name)))
            for family_index, family, graph, result in test_features:
                prediction, distances = predict_classifier(fitted, result["features"], result["valid"])
                row = dict(pair=pair, fold=fold, true_family=family, graph_index=graph,
                    predicted_family=FAMILIES[prediction] if prediction >= 0 else "unclassified",
                    correct=prediction == family_index, feature_valid=result["valid"],
                    invalid_reason=result["invalid_reason"], true_class_supported=bool(fitted["supported"][family_index]),
                    true_class_valid_training_count=int(fitted["valid_training_count"][family_index]),
                    true_class_training_complete=bool(fitted["class_training_complete"][family_index]),
                    all_training_valid=fitted["all_training_valid"],
                    unsupported_classes=";".join(name for name, supported in zip(FAMILIES, fitted["supported"]) if not supported))
                row.update({"squared_distance_to_" + name: float(value) for name, value in zip(FAMILIES, distances)})
                predictions.append(row)
    summary = [metric_rows(predictions, "all")]
    for names in PAIRS:
        pair = "/".join(names)
        subset = [row for row in predictions if row["pair"] == pair]
        summary.append(metric_rows(subset, "pair", pair=pair))
        for fold in range(4):
            summary.append(metric_rows([row for row in subset if row["fold"] == fold], "pair_fold", pair=pair, fold=fold))
    for fold in range(4):
        summary.append(metric_rows([row for row in predictions if row["fold"] == fold], "fold", fold=fold))
    confusion, class_metrics = [], []
    for family in FAMILIES:
        selected = [row for row in predictions if row["true_family"] == family]
        confusion.append(dict(true_family=family,
            unclassified=sum(row["predicted_family"] == "unclassified" for row in selected),
            **{name: sum(row["predicted_family"] == name for row in selected) for name in FAMILIES}))
        class_metrics.append(dict(family=family, n_cases=len(selected), n_correct=sum(row["correct"] for row in selected),
            accuracy=sum(row["correct"] for row in selected) / len(selected),
            n_unclassified=sum(row["predicted_family"] == "unclassified" for row in selected),
            n_true_class_unsupported=sum(not row["true_class_supported"] for row in selected),
            n_incomplete_training_class=sum(not row["true_class_training_complete"] for row in selected)))
    for path, digest in hashes.items():
        if sha(path) != digest:
            raise AssertionError("A recovery input changed during execution")
    tables = {"features": features, "predictions": predictions, "summary": summary,
              "confusion_counts": confusion, "class_metrics": class_metrics}
    for name, rows in tables.items():
        write_table(args.output_dir / f"{name}.csv", rows)
    manifest = dict(script_sha256=sha(__file__), input_sha256=hashes,
        main_manifest_sha256=hashes[str(manifest_path)], families=FAMILIES, feature_names=FEATURE_NAMES,
        feature_definition="Post0–500ms10ms counts; first collapse duplicate condition/group cells, then use the same additive condition+group residual operator at every unit/time bin. Adjusted unit Fano=total residual variance/dof divided unit mean count; area median2. Population mean-count residual variance/area mean unit count2. Cross total-count correlation1. Flatten within-trial matched residual-area10ms bins for five lag correlations; positive lag means CIP leads V3A. No raw mean rate or PSTH feature.",
        train_examples="For each pair/fold/class, each of two selected synthetic training graphs split into three96x2 complete-group subsets: sorted six training group positions(0,3),(1,4),(2,5), six examples/class. Both prototypes and scaling use these synthetic training examples only.",
        test_examples="Each of two distinct outer synthetic graphs supplies its192-trial example; rebin saved5ms counts to10ms. Twelve cases per pair/fold,192 cases total. No actual real train or test neural array is read by feature loader or classifier.",
        classifier="Nearest class centroid in standardized10-feature space, population SD estimated across finite TRAIN examples of all six classes and floored1e-6. No hyperparameter choice. Ties resolve in fixed FAMILIES order.",
        invalid_policy="Any undefined necessary feature or silent-unit Fano marks the example invalid. Invalid test cases remain in all accuracy denominators and are errors/unclassified. Invalid training rows remain visible in feature CSV but are excluded from numerical scaling/centroids; report per-class valid counts and incomplete-training flags. No valid example means unsupported class; no supported class means every test case unclassified.",
        chance="One-sixth descriptive uniform-guess benchmark only; not a significance test. Macro accuracy averages six class recalls including unclassified errors.",
        calibration_status="All main-selected generators are retained as-is, including flagged cases where no candidate satisfied rate closure. These flags are metadata only and never classifier inputs; no rescue, family omission, or parameter reselection occurs.",
        retained_calibration_fallbacks=calibration_fallbacks,
        graph_dependence="Graph seeds depend on recording pair, not outer fold. Each pair reuses the same two training potential graphs and same two distinct outer potential graphs across four folds and all architecture gates. Across four pairs there are eight unique training and eight unique outer potential graphs, not192 independent circuits. Within-graph training subsets and repeated-fold cases are dependent; no independent-case bootstrap or significance test is performed.",
        scope="Restricted synthetic-family sanity check conditional on real-training-selected current/noise parameters, fixed noise grid, small observed-sized network and two graph seeds per split. This can distinguish fitted generator distributions, including parameter fingerprints; it does not prove anatomical identifiability or independent-animal replication. Missing alternatives include delayed common external input, hidden populations and other cell/synaptic/drive families. No outer metrics or classifier test labels tune any model/feature/hyperparameter.",
        prototypes=prototypes, rows={name: len(rows) for name, rows in tables.items()})
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary[0]), flush=True)


if __name__ == "__main__":
    main()
