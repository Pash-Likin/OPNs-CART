"""Regression checks against scikit-learn and pooled OOF aggregation."""
from pathlib import Path
import csv
import tempfile
import json
import sys
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
sys.dont_write_bytecode = True
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.datasets import make_classification
from metrics import classification_metrics
from reporting import build_reports
from backfill_metrics import backfill
from baselines import BaselineModel
from variants import replay
import cohorts
from cohorts import combine_groups, prepare_splits, import_cohort, load_cohort


def check_metrics():
    random = np.random.default_rng(20261113)
    checks = 0
    for labels in (np.arange(2), np.arange(5), np.array(["A", "B", "C"])):
        for count in (1, 7, 100):
            for _ in range(12):
                truth = random.choice(labels, count)
                prediction = random.choice(labels, count)
                scores, details = classification_metrics(truth, prediction, labels)
                assert scores["accuracy"] == accuracy_score(truth, prediction)
                for average in ("macro", "weighted"):
                    expected = f1_score(truth, prediction, labels=labels, average=average, zero_division=0)
                    assert abs(scores[average + "_f1"] - expected) < 1e-14
                assert sum(detail["support"] for detail in details) == count
                checks += 1
    return checks


def check_oof():
    # Two folds omit one class. A pooled OOF F1 differs from the mean fold F1.
    truths = [[0, 0], [0, 1], [1, 1]]
    predictions = [[0, 0], [0, 0], [0, 1]]
    records = {}
    for outer, (truth, prediction) in enumerate(zip(truths, predictions)):
        scores, _ = classification_metrics(truth, prediction, [0, 1])
        final = {"accuracy": scores["accuracy"], "fit_seconds": 1.0, "fit_cpu_seconds": 1.0,
                 "resources": {"peak_process_RSS_bytes": 100},
                 "complexity": {"node_candidates_evaluated": 1, "threshold_evaluations": 1}}
        records["toy", "original", outer] = {"job": {"status": "COMPLETED", "final": final},
            "predictions": {"y_true": np.array(truth), "prediction": np.array(prediction),
                            "evaluation_indices": np.arange(2 * outer, 2 * outer + 2)}}
    protocol = {"profile": "fixed", "datasets": ["toy"], "variants": ["original"],
                "repeats": 1, "planned_jobs": 3}
    with tempfile.TemporaryDirectory() as directory:
        report = build_reports(protocol, records, {"toy": 6}, {"toy": [0, 1]}, directory, "test")
    pooled = f1_score(np.concatenate(truths), np.concatenate(predictions), average="macro") * 100
    assert abs(report["models"][0]["mean_macro_f1_percent"] - pooled) < 1e-12
    assert abs(pooled - np.mean([classification_metrics(y, p, [0, 1])[0]["macro_f1"] * 100
                                 for y, p in zip(truths, predictions)])) > 1
    return 1


def check_baselines():
    for class_count in (3, 10):
        X, y = make_classification(n_samples=180, n_features=6, n_informative=5,
                                   n_redundant=0, n_classes=class_count, n_clusters_per_class=1, random_state=13)
        X[::11, 0] = np.nan
        for name in ("cart_gini", "cart_ccp"):
            model = BaselineModel(name, seed=42, max_depth=5, min_samples_leaf=2,
                                  ccp_alpha=0.01 if name == "cart_ccp" else 0).fit(X, y)
            np.testing.assert_array_equal(replay(model.json(), X), model.predict_channels(X))
    groups = np.repeat(np.arange(30), 3)
    grouped_X = np.arange(90 * 2, dtype=float).reshape(90, 2)
    grouped_y = np.tile([0, 1, 2], 30)
    grouped_X[3] = grouped_X[0]
    merged = combine_groups(grouped_X, groups)
    assert merged[0] == merged[3] == merged[5]
    folds = prepare_splits(grouped_X, grouped_y, groups, 1, "strictgroups")
    for fold in folds:
        assert not len(np.intersect1d(merged[fold["train"]], merged[fold["test"]]))
    return 5


def check_external_reporting():
    methods = ["fast_exact", "cart_gini", "cart_ccp", "cart_elc", "shape2cart", "odt"]
    records = {}
    for method in methods:
        for outer in range(3):
            final = {"accuracy": 0.5, "fit_seconds": 1.0,
                     "fit_cpu_seconds": None if method == "cart_elc" else 0.5,
                     "fit_timing_scope": "native fit",
                     "resources": {"peak_process_RSS_bytes": 100},
                     "complexity": {"node_candidates_evaluated": None,
                                    "threshold_evaluations": None,
                                    "fit_timing_scope": "native fit"}}
            if method in ("cart_elc", "odt"):
                final["complexity"].update(depth=outer % 2, nodes=1 + 2 * (outer % 2), leaves=1 + outer % 2)
            records["toy", method, outer] = {
                "job": {"status": "COMPLETED", "final": final},
                "predictions": {"y_true": np.array([0, 1]), "prediction": np.array([0, 0]),
                                "evaluation_indices": np.arange(2 * outer, 2 * outer + 2)}}
    protocol = {"profile": "fixed", "datasets": ["toy"], "variants": methods,
                "reference_variant": "fast_exact", "repeats": 1, "planned_jobs": 18}
    with tempfile.TemporaryDirectory() as directory:
        report = build_reports(protocol, records, {"toy": 6}, {"toy": [0, 1]}, directory, "test")
        with (Path(directory) / "DATASET_RESULTS.csv").open(encoding="utf-8-sig", newline="") as stream:
            by_method = {row["variant"]: row for row in csv.DictReader(stream)}
        for method in ("cart_elc", "odt"):
            assert by_method[method]["constant_trees"] == "2"
            assert by_method[method]["tree_depth_observed_folds"] == "3"
    assert report["status_counts"] == {"COMPLETED": 18}
    assert [row["variant"] for row in report["models"]] == methods
    assert all(row["complete_datasets"] == 1 for row in report["models"])
    return 1


def check_import():
    package = Path(__file__).resolve().parent
    random = np.random.default_rng(371)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        original = Path("config/original_v4/PROTOCOL.json")
        (root / original.parent).mkdir(parents=True)
        (root / original).write_bytes((package / original).read_bytes())
        X = random.normal(size=(90, 4))
        labels = np.arange(90) % 3
        np.savez_compressed(root / "toy.npz", X=X, y=labels)
        manifest = {"role": "development", "inclusion_rule": "synthetic regression test",
                    "datasets": [{"name": "toy", "npz": "toy.npz", "prior_exposure": "unknown"}]}
        (root / "request.json").write_text(json.dumps(manifest), encoding="utf-8")
        with patch.object(cohorts, "ROOT", root):
            result = import_cohort(root / "request.json", "toy_cohort")
            assert result["included"] == 1
            loaded = load_cohort("toy_cohort")
            assert loaded["independent_confirmation_established"] is False
            assert len(loaded["split_files"]) == 1
            manifest["role"] = "confirmation_candidate"
            manifest["datasets"][0]["npz"] = str(package / "data/pmlb_appendicitis.npz")
            manifest["datasets"][0]["prior_exposure"] = "declared_unseen"
            (root / "request.json").write_text(json.dumps(manifest), encoding="utf-8")
            try:
                import_cohort(root / "request.json", "overlap")
            except ValueError as error:
                assert "historical overlap" in str(error)
            else:
                raise AssertionError("Historical duplicate was accepted as a confirmation candidate")
    return 2


def check_partial_readback():
    import run
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        source = root / "source"
        protocol = {"datasets": ["toy"], "variants": ["cart_gini"], "reference_variant": "cart_gini",
                    "repeats": 1, "planned_jobs": 3, "profile": "fixed",
                    "dataset_metadata": {"toy": {"samples": 6}}}
        run.write(source / "PROTOCOL.json", protocol)
        final = source / "runs/toy/cart_gini/outer_0/final"
        run.write(final / "model.json", {"classes": [0, 1]})
        np.savez_compressed(final / "predictions.npz", y_true=[0, 1], prediction=[0, 0], evaluation_indices=[0, 1])
        record = {"accuracy": 0.5, "fit_seconds": 1, "fit_cpu_seconds": 1,
                  "resources": {"peak_process_RSS_bytes": 100},
                  "complexity": {"node_candidates_evaluated": None, "threshold_evaluations": None},
                  "file_hashes": {name: run.sha(final / name) for name in ("model.json", "predictions.npz")}}
        run.write(final.parent / "JOB.json", {"status": "COMPLETED", "final": record,
                                             "protocol_sha256": run.sha(source / "PROTOCOL.json")})
        report = backfill(source, root / "report")
        assert report["models"][0]["complete_datasets"] == 0
        assert report["models"][0]["mean_macro_f1_percent"] is None
    return 1


def check_extended_cohort():
    root = Path(__file__).resolve().parent
    description = load_cohort("paper24_grouped")
    checked = 0
    import gzip
    for dataset, relative in description["data_files"].items():
        with np.load(root / relative, allow_pickle=False) as data:
            X, labels, groups = data["X"], data["y"], data["groups_strict"]
        with gzip.open(root / description["split_files"][dataset], "rt", encoding="utf-8") as stream:
            splits = json.load(stream)
        assert len(splits) == 15
        for fold in splits:
            train, test = np.array(fold["train"]), np.array(fold["test"])
            np.testing.assert_array_equal(np.sort(np.concatenate((train, test))), np.arange(len(X)))
            assert set(labels[train]) == set(labels)
            assert not len(np.intersect1d(groups[train], groups[test]))
            for inner in fold["inner"]:
                np.testing.assert_array_equal(np.sort(inner["train"] + inner["validation"]), np.sort(train))
                assert set(labels[inner["train"]]) == set(labels)
                assert not len(np.intersect1d(groups[inner["train"]], groups[inner["validation"]]))
            checked += 1
    return checked


if __name__ == "__main__":
    print(json.dumps({"metric_regressions": check_metrics(), "pooled_oof_regressions": check_oof(),
                      "all_six_reporting_regressions": check_external_reporting(),
                      "baseline_and_group_regressions": check_baselines(),
                      "cohort_import_regressions": check_import(),
                      "partial_oof_readback_regressions": check_partial_readback(),
                      "grouped_paper24_outer_folds_checked": check_extended_cohort(),
                      "status": "PASSED"}, indent=2))
