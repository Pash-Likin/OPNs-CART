"""Regression checks for pairing budgets, exact engines and saved-model replay."""
from pathlib import Path
import argparse
import gzip
import json
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor"))
sys.dont_write_bytecode = True
import numpy as np
from opns_native_ensemble.encoding import FeatureBank
from opns_native_ensemble.split_exact import find_best_channel_threshold
from variants import VARIANTS, TrialModel, TrialBank, vectorized_threshold, replay
from run import load_splits, write, environment, verify_package


def check_thresholds():
    generator = np.random.default_rng(73013)
    checks = 0
    for count in (2, 7, 41, 150):
        for classes in (2, 5):
            for minimum in (0.2, 1.0, 5.0):
                for duplicate in (False, True):
                    values = generator.normal(size=count)
                    if duplicate:
                        values = np.round(values)
                    labels = generator.integers(classes, size=count)
                    weights = generator.uniform(0, 2, size=count)
                    weights[::7] = 0
                    mask = (generator.random(count) > 0.15).astype(float)
                    active = mask > 0
                    counts = np.bincount(labels[active], weights=weights[active], minlength=classes)
                    total = float(counts.sum())
                    impurity = float(1 - np.sum((counts / total) ** 2)) if total else 0.0
                    arguments = (values, mask, weights, labels, classes, total, impurity, max(total, 1), minimum)
                    a, b = {"threshold_evaluations": 0}, {"threshold_evaluations": 0}
                    reference = find_best_channel_threshold(*arguments, audit=a)
                    optimized = vectorized_threshold(*arguments, audit=b)
                    assert a == b
                    assert (reference is None) == (optimized is None)
                    if reference is not None:
                        np.testing.assert_array_equal(reference, optimized)
                    checks += 1
    return checks


def check_models():
    generator = np.random.default_rng(11913)
    checks = 0
    for dimensions in (1, 2, 5, 10):
        X = generator.normal(size=(72, dimensions))
        X[::9, 0] = np.nan
        labels = generator.integers(0, 3, size=len(X))
        query = generator.normal(size=(17, dimensions))
        parameters = {"max_depth": 4, "min_samples_leaf": 2, "c_param": 2, "rho_param": 0.5}
        original = TrialModel("original", seed=42, **parameters).fit(X, labels)
        expected = original.predict_channels(query)
        reference = original.json()
        for name in VARIANTS:
            model = TrialModel(name, seed=42, **parameters).fit(X, labels)
            actual = model.predict_channels(query)
            data = model.json()
            np.testing.assert_array_equal(replay(data, query), actual)
            if name in ("original", "cached_exact", "fast_exact"):
                np.testing.assert_array_equal(expected, actual)
                assert reference["root"] == data["root"]
                assert reference["candidate_log"] == data["candidate_log"]
                assert reference["search_counters"] == data["search_counters"]
            if name == "pair_cap4":
                for draw in data["candidate_log"]:
                    assert sum(data["bank"][index]["kind"] == "pair" for index in draw) <= 4
            checks += 1
        bank = TrialBank(dimensions, 42, VARIANTS["matching2"], X, 1)
        pairs = [candidate.feature_indices for candidate in bank.candidates if candidate.kind == "pair"]
        assert len(pairs) == len(set(pairs))
        assert len(pairs) <= 2 * (dimensions // 2)
        assert all(a < b for a, b in pairs)
        repeated = TrialModel("cached_exact", seed=42, cache_mb=0, **parameters).fit(X, labels)
        np.testing.assert_array_equal(expected, repeated.predict_channels(query))
    # Three classes with rare labels, constant values, and all-missing columns.
    X = np.column_stack((np.ones(30), np.full(30, np.nan), np.arange(30)))
    labels = np.arange(30) % 3
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        for name in VARIANTS:
            model = TrialModel(name, seed=6, max_depth=3, min_samples_leaf=1).fit(X, labels)
            np.testing.assert_array_equal(replay(model.json(), X), model.predict_channels(X))
            checks += 1
    return checks


def check_protocol():
    metadata = json.loads((ROOT / "protocol/DATASETS.json").read_text(encoding="utf-8"))
    splits = load_splits()
    checked_folds = 0
    for dataset in metadata:
        with np.load(ROOT / "data" / f"{dataset}.npz", allow_pickle=False) as archive:
            X, labels, groups = archive["X"], archive["y"], archive["groups"]
        assert X.shape == (metadata[dataset]["samples"], metadata[dataset]["features"])
        all_classes = set(labels)
        assert len(splits[dataset]) == 15
        for fold in splits[dataset]:
            train, test = np.array(fold["train"]), np.array(fold["test"])
            np.testing.assert_array_equal(np.sort(np.concatenate((train, test))), np.arange(len(X)))
            assert set(labels[train]) == all_classes
            assert not len(np.intersect1d(groups[train], groups[test]))
            assert len(fold["inner"]) == 2
            for inner in fold["inner"]:
                inner_train = np.array(inner["train"])
                validation = np.array(inner["validation"])
                np.testing.assert_array_equal(np.sort(np.concatenate((inner_train, validation))), np.sort(train))
                assert set(labels[inner_train]) == all_classes
                assert not len(np.intersect1d(groups[inner_train], groups[validation]))
            checked_folds += 1
    return checked_folds


def check_historical():
    checks = []
    splits = load_splits()
    with gzip.open(ROOT / "validation/HISTORICAL_FIXTURES.json.gz", "rt", encoding="utf-8") as stream:
        fixtures = json.load(stream)
    for dataset, fixture in fixtures.items():
        fold = splits[dataset][0]
        with np.load(ROOT / "data" / f"{dataset}.npz", allow_pickle=False) as archive:
            X, labels = archive["X"], archive["y"]
        train, test = np.array(fold["train"]), np.array(fold["test"])
        expected_channels = replay(fixture, X[test])
        with np.load(ROOT / "validation" / f"{dataset}_HISTORICAL_PREDICTIONS.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(test, archive["evaluation_indices"])
            np.testing.assert_array_equal(train, archive["train_indices"])
            np.testing.assert_array_equal(expected_channels, archive["spectral_channels"])
        for name in ("original", "cached_exact", "fast_exact"):
            model = TrialModel(name, seed=fixture["seed"], **fixture["parameters"]).fit(X[train], labels[train])
            data = model.json()
            np.testing.assert_array_equal(expected_channels, model.predict_channels(X[test]))
            assert fixture["root"] == data["root"]
            assert fixture["bank"] == data["bank"]
            assert fixture["candidate_log"] == data["candidate_log"]
            assert fixture["search_counters"] == data["search_counters"]
            checks.append({"dataset": dataset, "variant": name, "outer": 0, "exact_match": True})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "outputs/SELFCHECK.json"))
    args = parser.parse_args()
    started = time.perf_counter()
    verify_package()
    threshold_checks = check_thresholds()
    model_checks = check_models()
    checked_folds = check_protocol()
    historical_checks = check_historical()
    report = {"status": "PASSED", "threshold_regressions": threshold_checks,
              "model_regressions": model_checks, "audited_outer_folds_checked": checked_folds,
              "historical_model_checks": historical_checks,
              "environment": environment(), "elapsed_seconds": time.perf_counter() - started}
    write(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
