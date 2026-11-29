"""
OPNs Development Benchmark Suite
Runs 3-fold cross validation across 8 benchmark datasets, comparing:
B-RF, B-XGB, F-RF, F-XGB, N-RF, N-GB, D-RF, D-GB.
Outputs development runs, channel activity metrics, and mechanism diagnosis.
"""

import json
import time
from typing import Any, Dict, List, Tuple
import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine, load_digits, load_iris, load_diabetes
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from .native_forest import NativeOPNsRandomForestClassifier
from .native_boost import NativeOPNsGBDTClassifier
from .baselines import IndependentDualRF, IndependentDualGBDT, generate_feature_enhanced_data
from .evaluation import compute_classification_metrics, compute_channel_activity_metrics
from .encoding import FeatureBank


def get_development_datasets() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    datasets = {}

    # 1. Breast Cancer (Medical diagnosis, Binary, 569 samples, 30 features)
    bc = load_breast_cancer()
    datasets["breast_cancer"] = (bc.data.astype(np.float64), bc.target.astype(int))

    # 2. Wine (Chemical analysis, Multiclass 3, 178 samples, 13 features)
    wine = load_wine()
    datasets["wine"] = (wine.data.astype(np.float64), wine.target.astype(int))

    # 3. Digits (Vision pixel representations, Multiclass 10, subsample 600 samples)
    digits = load_digits()
    sub_idx = np.random.default_rng(42).choice(len(digits.target), size=600, replace=False)
    datasets["digits"] = (digits.data[sub_idx].astype(np.float64), digits.target[sub_idx].astype(int))

    # 4. Synthetic XOR (Geometric non-linear, 600 samples, 4 features)
    rng = np.random.default_rng(20261008)
    X_xor = rng.normal(size=(600, 4))
    y_xor = ((X_xor[:, 0] > 0) ^ (X_xor[:, 1] > 0)).astype(int)
    datasets["synthetic_xor"] = (X_xor, y_xor)

    # 5. Synthetic Oblique (Oblique linear hyperplane, 800 samples, 8 features)
    X_obl = rng.normal(size=(800, 8))
    lin_comb = 0.5 * X_obl[:, 0] - 0.7 * X_obl[:, 1] + 0.3 * X_obl[:, 2]
    y_obl = (lin_comb > 0).astype(int)
    datasets["synthetic_oblique"] = (X_obl, y_obl)

    # 6. Synthetic Dual Threshold (Channelwise asymmetric boundaries, 600 samples, 6 features)
    X_dt = rng.normal(size=(600, 6))
    cond1 = (X_dt[:, 0] + X_dt[:, 1]) > 0.2
    cond2 = (X_dt[:, 0] - X_dt[:, 1]) < -0.2
    y_dt = (cond1 | cond2).astype(int)
    datasets["synthetic_dual_threshold"] = (X_dt, y_dt)

    # 7. Synthetic Redundant (High collinearity / feature redundancy, 800 samples, 12 features)
    X_base = rng.normal(size=(800, 4))
    X_red = np.hstack([X_base, X_base + 0.1 * rng.normal(size=(800, 4)), rng.normal(size=(800, 4))])
    y_red = (X_base[:, 0] + X_base[:, 1] > 0.1).astype(int)
    datasets["synthetic_redundant"] = (X_red, y_red)

    # 8. Synthetic Noisy (Low signal-to-noise ratio, 600 samples, 10 features, 5 informative)
    X_ns = rng.normal(size=(600, 10))
    y_ns = (np.sum(X_ns[:, :5], axis=1) > 0.0).astype(int)
    datasets["synthetic_noisy"] = (X_ns, y_ns)

    # --- NEW DIVERSE DATASETS (9 to 16) ---

    # 9. Iris (Botanical morphology, Multiclass 3, 150 samples, 4 features)
    iris = load_iris()
    datasets["iris"] = (iris.data.astype(np.float64), iris.target.astype(int))

    # 10. Diabetes (Clinical tabular, Binary median cut, 442 samples, 10 features)
    diab = load_diabetes()
    y_diab_binary = (diab.target > np.median(diab.target)).astype(int)
    datasets["diabetes_binary"] = (diab.data.astype(np.float64), y_diab_binary)

    # 11. Synthetic Concentric Circles (Radial non-linear symmetry, 600 samples, 4 features)
    X_circ = rng.normal(scale=1.5, size=(600, 4))
    radius_sq = X_circ[:, 0] ** 2 + X_circ[:, 1] ** 2
    y_circ = ((radius_sq > 1.2) & (radius_sq < 3.8)).astype(int)
    datasets["synthetic_circle"] = (X_circ, y_circ)

    # 12. Synthetic Moons (Interlocking crescent manifolds, 600 samples, 4 features)
    t = rng.uniform(0, np.pi, size=300)
    moon1_x = np.cos(t) + rng.normal(scale=0.1, size=300)
    moon1_y = np.sin(t) + rng.normal(scale=0.1, size=300)
    moon2_x = 1.0 - np.cos(t) + rng.normal(scale=0.1, size=300)
    moon2_y = 1.0 - np.sin(t) - 0.5 + rng.normal(scale=0.1, size=300)
    X_moons_2d = np.vstack([np.column_stack([moon1_x, moon1_y]), np.column_stack([moon2_x, moon2_y])])
    X_moons = np.hstack([X_moons_2d, rng.normal(size=(600, 2))])
    y_moons = np.array([0] * 300 + [1] * 300)
    datasets["synthetic_moons"] = (X_moons, y_moons)

    # 13. Synthetic Imbalanced (Severe class ratio 90:10, 800 samples, 8 features)
    X_imb = rng.normal(size=(800, 8))
    score_imb = X_imb[:, 0] + 0.8 * X_imb[:, 1]
    cutoff = np.percentile(score_imb, 90)
    y_imb = (score_imb >= cutoff).astype(int)  # exactly 10% positive class
    datasets["synthetic_imbalanced"] = (X_imb, y_imb)

    # 14. Synthetic High-Dimensional (Sparse informative signal, 500 samples, 40 features, 6 informative)
    X_hd = rng.normal(size=(500, 40))
    score_hd = 0.6 * X_hd[:, 0] - 0.5 * X_hd[:, 1] + 0.4 * X_hd[:, 2] + 0.5 * X_hd[:, 3] - 0.4 * X_hd[:, 4] + 0.3 * X_hd[:, 5]
    y_hd = (score_hd > 0.0).astype(int)
    datasets["synthetic_high_dimensional"] = (X_hd, y_hd)

    # 15. Synthetic Spiral (Multi-branch topological manifold, Multiclass 3, 600 samples, 4 features)
    theta = rng.uniform(0.5, 3.5 * np.pi, size=200)
    r = theta / (3.5 * np.pi)
    c0_x = r * np.cos(theta) + rng.normal(scale=0.08, size=200)
    c0_y = r * np.sin(theta) + rng.normal(scale=0.08, size=200)
    c1_x = r * np.cos(theta + 2 * np.pi / 3) + rng.normal(scale=0.08, size=200)
    c1_y = r * np.sin(theta + 2 * np.pi / 3) + rng.normal(scale=0.08, size=200)
    c2_x = r * np.cos(theta + 4 * np.pi / 3) + rng.normal(scale=0.08, size=200)
    c2_y = r * np.sin(theta + 4 * np.pi / 3) + rng.normal(scale=0.08, size=200)
    X_sp_2d = np.vstack([np.column_stack([c0_x, c0_y]), np.column_stack([c1_x, c1_y]), np.column_stack([c2_x, c2_y])])
    X_sp = np.hstack([X_sp_2d, rng.normal(size=(600, 2))])
    y_sp = np.array([0] * 200 + [1] * 200 + [2] * 200)
    datasets["synthetic_spiral"] = (X_sp, y_sp)

    # 16. Synthetic Clustered Multiclass (4 overlapping Gaussian clusters in 8D, Multiclass 4, 800 samples)
    X_cl0 = rng.normal(loc=[-1.5, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], scale=0.8, size=(200, 8))
    X_cl1 = rng.normal(loc=[1.5, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], scale=0.8, size=(200, 8))
    X_cl2 = rng.normal(loc=[0.0, 1.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], scale=0.8, size=(200, 8))
    X_cl3 = rng.normal(loc=[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0], scale=0.8, size=(200, 8))
    X_cl = np.vstack([X_cl0, X_cl1, X_cl2, X_cl3])
    y_cl = np.array([0] * 200 + [1] * 200 + [2] * 200 + [3] * 200)
    datasets["synthetic_clustered_multiclass"] = (X_cl, y_cl)

    return datasets


def run_benchmark(
    n_splits: int = 3,
    rf_trees: int = 30,
    gb_trees: int = 30,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    raise RuntimeError('Legacy benchmark protocol is retired after audit. Use scripts/run_repair_benchmark.py with a fresh run-id for matched fold-local controls and immutable evidence.')
    datasets = get_development_datasets()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    all_results = {}
    channel_activity_records = {}

    print(f"Starting development benchmark on {len(datasets)} datasets with {n_splits}-fold CV...")

    for dname, (X, y) in datasets.items():
        print(f"\n--- Benchmarking dataset: {dname} (shape={X.shape}, classes={len(np.unique(y))}) ---")
        dataset_records: Dict[str, List[Dict[str, float]]] = {
            "B-RF": [],
            "B-XGB": [],
            "F-RF": [],
            "F-XGB": [],
            "D-RF": [],
            "D-GB": [],
            "N-RF": [],
            "N-GB": [],
        }
        activity_records: List[Dict[str, float]] = []

        # Build feature bank for F-* models
        fbank = FeatureBank(n_features=X.shape[1], seed=seed)
        X_enhanced = generate_feature_enhanced_data(X, fbank)

        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_te, y_te = X[test_idx], y[test_idx]

            X_enh_tr, X_enh_te = X_enhanced[train_idx], X_enhanced[test_idx]

            # 1. B-RF
            m_brf = RandomForestClassifier(n_estimators=rf_trees, max_depth=6, random_state=seed + fold)
            m_brf.fit(X_tr, y_tr)
            dataset_records["B-RF"].append(compute_classification_metrics(y_te, m_brf.predict(X_te), m_brf.predict_proba(X_te)))

            # 2. B-XGB
            m_bxgb = XGBClassifier(n_estimators=gb_trees, max_depth=3, learning_rate=0.1, random_state=seed + fold, eval_metric="logloss")
            m_bxgb.fit(X_tr, y_tr)
            dataset_records["B-XGB"].append(compute_classification_metrics(y_te, m_bxgb.predict(X_te), m_bxgb.predict_proba(X_te)))

            # 3. F-RF
            m_frf = RandomForestClassifier(n_estimators=rf_trees, max_depth=6, random_state=seed + fold)
            m_frf.fit(X_enh_tr, y_tr)
            dataset_records["F-RF"].append(compute_classification_metrics(y_te, m_frf.predict(X_enh_te), m_frf.predict_proba(X_enh_te)))

            # 4. F-XGB
            m_fxgb = XGBClassifier(n_estimators=gb_trees, max_depth=3, learning_rate=0.1, random_state=seed + fold, eval_metric="logloss")
            m_fxgb.fit(X_enh_tr, y_tr)
            dataset_records["F-XGB"].append(compute_classification_metrics(y_te, m_fxgb.predict(X_enh_te), m_fxgb.predict_proba(X_enh_te)))

            # 5. D-RF
            m_drf = IndependentDualRF(n_estimators=rf_trees, max_depth=6, random_state=seed + fold)
            m_drf.fit(X_tr, y_tr)
            dataset_records["D-RF"].append(compute_classification_metrics(y_te, m_drf.predict(X_te), m_drf.predict_proba(X_te)))

            # 6. D-GB
            m_dgb = IndependentDualGBDT(n_estimators=gb_trees, max_depth=3, learning_rate=0.1, random_state=seed + fold)
            m_dgb.fit(X_tr, y_tr)
            dataset_records["D-GB"].append(compute_classification_metrics(y_te, m_dgb.predict(X_te), m_dgb.predict_proba(X_te)))

            # 7. N-RF (Native OPNs Random Forest)
            m_nrf = NativeOPNsRandomForestClassifier(n_estimators=rf_trees, max_depth=6, random_state=seed + fold)
            m_nrf.fit(X_tr, y_tr)
            dataset_records["N-RF"].append(compute_classification_metrics(y_te, m_nrf.predict(X_te), m_nrf.predict_proba(X_te)))

            # 8. N-GB (Native OPNs GBDT)
            m_ngb = NativeOPNsGBDTClassifier(n_estimators=gb_trees, max_depth=3, learning_rate=0.1, random_state=seed + fold)
            m_ngb.fit(X_tr, y_tr)
            dataset_records["N-GB"].append(compute_classification_metrics(y_te, m_ngb.predict(X_te), m_ngb.predict_proba(X_te)))

            # Channel activity check
            act_rf = compute_channel_activity_metrics(m_nrf, X_te)
            act_gb = compute_channel_activity_metrics(m_ngb, X_te)
            activity_records.append({"fold": fold, "nrf_activity": act_rf, "ngb_activity": act_gb})

        # Summary for dataset
        summary = {}
        for mname, metrics_list in dataset_records.items():
            avg_ba = float(np.mean([m["balanced_accuracy"] for m in metrics_list]))
            avg_acc = float(np.mean([m["accuracy"] for m in metrics_list]))
            avg_f1 = float(np.mean([m["macro_f1"] for m in metrics_list]))
            summary[mname] = {"balanced_accuracy": avg_ba, "accuracy": avg_acc, "macro_f1": avg_f1}
            print(f"  {mname:6s} -> BA: {avg_ba:.4f}, Acc: {avg_acc:.4f}, Macro-F1: {avg_f1:.4f}")

        all_results[dname] = summary
        channel_activity_records[dname] = activity_records

    return all_results, channel_activity_records
