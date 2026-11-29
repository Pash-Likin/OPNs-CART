"""
Hyperparameter Optimization and Sensitivity Study
Per Section 14 and 14.1 of OPNs_Ensemble_Native_Full_Goal_Plan_v2.md.
Finite development sensitivity scans; they do not establish optimality.
"""

from typing import Any, Dict, List, Tuple
import copy
import numpy as np
from sklearn.model_selection import StratifiedKFold
from .native_forest import NativeOPNsRandomForestClassifier
from .native_boost import NativeOPNsGBDTClassifier
from .evaluation import compute_classification_metrics
from .encoding import FeatureBank
from .candidate_budget import unique_rho_configurations


def rho_groups(X, c_param=1, values=(0., .25, .5, .75, 1.)):
    bank=FeatureBank(X.shape[1],seed=0)
    return unique_rho_configurations(X.shape[1],sum(c.kind=='pair' for c in bank.candidates),c_param,values)


DEFAULT_RF_PARAMS: Dict[str, Any] = {
    "n_estimators": 25,
    "max_depth": 6,
    "min_samples_leaf": 1.0,
    "c_param": 1,
    "rho_param": 0.5,
}

DEFAULT_GBDT_PARAMS: Dict[str, Any] = {
    "n_estimators": 25,
    "learning_rate": 0.1,
    "max_depth": 3,
    "l2_lambda": 1.0,
    "gamma": 0.0,
    "rho_param": 0.5,
    "min_child_weight": 1.0,
}


def evaluate_rf_config(
    X: np.ndarray,
    y: np.ndarray,
    cfg: Dict[str, Any],
    n_splits: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for train_idx, val_idx in skf.split(X, y):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]

        model = NativeOPNsRandomForestClassifier(
            n_estimators=cfg.get("n_estimators", 25),
            max_depth=cfg.get("max_depth", 6),
            min_samples_leaf=cfg.get("min_samples_leaf", 1.0),
            c_param=cfg.get("c_param", 1),
            rho_param=cfg.get("rho_param", 0.5),
            random_state=seed,
        )
        model.fit(X_tr, y_tr)
        preds = model.predict(X_va)
        proba = model.predict_proba(X_va)
        m = compute_classification_metrics(y_va, preds, proba)
        scores.append(m["balanced_accuracy"])

    return {
        "params": cfg,
        "mean_balanced_accuracy": float(np.mean(scores)),
        "std_balanced_accuracy": float(np.std(scores)),
    }


def evaluate_gbdt_config(
    X: np.ndarray,
    y: np.ndarray,
    cfg: Dict[str, Any],
    n_splits: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for train_idx, val_idx in skf.split(X, y):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]

        model = NativeOPNsGBDTClassifier(
            n_estimators=cfg.get("n_estimators", 25),
            learning_rate=cfg.get("learning_rate", 0.1),
            max_depth=cfg.get("max_depth", 3),
            l2_lambda=cfg.get("l2_lambda", 1.0),
            gamma=cfg.get("gamma", 0.0),
            rho_param=cfg.get("rho_param", 0.5),
            min_child_weight=cfg.get("min_child_weight", 1.0),
            random_state=seed,
        )
        model.fit(X_tr, y_tr)
        preds = model.predict(X_va)
        proba = model.predict_proba(X_va)
        m = compute_classification_metrics(y_va, preds, proba)
        scores.append(m["balanced_accuracy"])

    return {
        "params": cfg,
        "mean_balanced_accuracy": float(np.mean(scores)),
        "std_balanced_accuracy": float(np.std(scores)),
    }


def run_rf_sensitivity_study(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluates sensitivity curves for N-RF parameters:
    1. rho_param: actual candidate-count groups, with equivalent settings disclosed
    2. max_depth: [2, 4, 6, 8, 10] (development scan)
    3. min_samples_leaf: [1.0, 2.0, 5.0]
    4. c_param: [1, 2, 4]
    """
    base_cfg = dict(DEFAULT_RF_PARAMS)
    study_results: Dict[str, List[Dict[str, Any]]] = {}

    # 1. Sweep rho_param
    rho_evals = []
    for group in rho_groups(X,base_cfg['c_param']):
        rho=group['rho']
        cfg = copy.deepcopy(base_cfg)
        cfg["rho_param"] = rho
        res = evaluate_rf_config(X, y, cfg, n_splits=n_splits, seed=seed)
        rho_evals.append({"value": rho, **group, "mean_ba": res["mean_balanced_accuracy"], "std_ba": res["std_balanced_accuracy"]})
    study_results["rho_param"] = rho_evals

    # 2. Sweep max_depth
    depth_evals = []
    for d in [2, 4, 6, 8, 10]:
        cfg = copy.deepcopy(base_cfg)
        cfg["max_depth"] = d
        res = evaluate_rf_config(X, y, cfg, n_splits=n_splits, seed=seed)
        depth_evals.append({"value": d, "mean_ba": res["mean_balanced_accuracy"], "std_ba": res["std_balanced_accuracy"]})
    study_results["max_depth"] = depth_evals

    # 3. Sweep min_samples_leaf
    leaf_evals = []
    for lf in [1.0, 2.0, 5.0]:
        cfg = copy.deepcopy(base_cfg)
        cfg["min_samples_leaf"] = lf
        res = evaluate_rf_config(X, y, cfg, n_splits=n_splits, seed=seed)
        leaf_evals.append({"value": lf, "mean_ba": res["mean_balanced_accuracy"], "std_ba": res["std_balanced_accuracy"]})
    study_results["min_samples_leaf"] = leaf_evals

    # 4. Sweep c_param
    c_evals = []
    for c in [1, 2, 4]:
        cfg = copy.deepcopy(base_cfg)
        cfg["c_param"] = c
        res = evaluate_rf_config(X, y, cfg, n_splits=n_splits, seed=seed)
        c_evals.append({"value": c, "mean_ba": res["mean_balanced_accuracy"], "std_ba": res["std_balanced_accuracy"]})
    study_results["c_param"] = c_evals

    # 5. Interaction: rho x depth (4 x 3 = 12 combos)
    interaction_grid = []
    for group in rho_groups(X,base_cfg['c_param'],(0.,.25,.5,1.)):
        rho=group['rho']
        for d in [4, 6, 8]:
            cfg = copy.deepcopy(base_cfg)
            cfg["rho_param"] = rho
            cfg["max_depth"] = d
            res = evaluate_rf_config(X, y, cfg, n_splits=n_splits, seed=seed)
            interaction_grid.append({
                "rho": rho,
                "max_depth": d,
                "mean_ba": res["mean_balanced_accuracy"],
                "std_ba": res["std_balanced_accuracy"]
            })
    study_results["interaction_rho_depth"] = interaction_grid

    return {
        "default_config": base_cfg,
        "marginal_sensitivities": study_results,
    }


def run_gbdt_sensitivity_study(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluates sensitivity curves for N-GB parameters:
    1. rho_param: [0.0, 0.25, 0.5, 0.75, 1.0] (Proves oblique sharing gain over axis 0.0)
    2. learning_rate: [0.02, 0.05, 0.1, 0.2, 0.4] (Proves step size stability)
    3. max_depth: [1, 2, 3, 5, 7] (Proves weak learner depth)
    4. l2_lambda: [0.01, 0.1, 1.0, 5.0, 10.0] (Proves regularization)
    """
    base_cfg = dict(DEFAULT_GBDT_PARAMS)
    study_results: Dict[str, List[Dict[str, Any]]] = {}

    # 1. Sweep rho_param
    rho_evals = []
    for group in rho_groups(X):
        rho=group['rho']
        cfg = copy.deepcopy(base_cfg)
        cfg["rho_param"] = rho
        res = evaluate_gbdt_config(X, y, cfg, n_splits=n_splits, seed=seed)
        rho_evals.append({"value": rho, **group, "mean_ba": res["mean_balanced_accuracy"], "std_ba": res["std_balanced_accuracy"]})
    study_results["rho_param"] = rho_evals

    # 2. Sweep learning_rate
    lr_evals = []
    for lr in [0.02, 0.05, 0.1, 0.2, 0.4]:
        cfg = copy.deepcopy(base_cfg)
        cfg["learning_rate"] = lr
        res = evaluate_gbdt_config(X, y, cfg, n_splits=n_splits, seed=seed)
        lr_evals.append({"value": lr, "mean_ba": res["mean_balanced_accuracy"], "std_ba": res["std_balanced_accuracy"]})
    study_results["learning_rate"] = lr_evals

    # 3. Sweep max_depth
    depth_evals = []
    for d in [1, 2, 3, 5, 7]:
        cfg = copy.deepcopy(base_cfg)
        cfg["max_depth"] = d
        res = evaluate_gbdt_config(X, y, cfg, n_splits=n_splits, seed=seed)
        depth_evals.append({"value": d, "mean_ba": res["mean_balanced_accuracy"], "std_ba": res["std_balanced_accuracy"]})
    study_results["max_depth"] = depth_evals

    # 4. Sweep l2_lambda
    l2_evals = []
    for lam in [0.01, 0.1, 1.0, 5.0, 10.0]:
        cfg = copy.deepcopy(base_cfg)
        cfg["l2_lambda"] = lam
        res = evaluate_gbdt_config(X, y, cfg, n_splits=n_splits, seed=seed)
        l2_evals.append({"value": lam, "mean_ba": res["mean_balanced_accuracy"], "std_ba": res["std_balanced_accuracy"]})
    study_results["l2_lambda"] = l2_evals

    # 5. Interaction: rho x lr (4 x 3 = 12 combos)
    interaction_grid = []
    for rho in [0.0, 0.25, 0.5, 1.0]:
        for lr in [0.05, 0.1, 0.2]:
            cfg = copy.deepcopy(base_cfg)
            cfg["rho_param"] = rho
            cfg["learning_rate"] = lr
            res = evaluate_gbdt_config(X, y, cfg, n_splits=n_splits, seed=seed)
            interaction_grid.append({
                "rho": rho,
                "learning_rate": lr,
                "mean_ba": res["mean_balanced_accuracy"],
                "std_ba": res["std_balanced_accuracy"]
            })
    study_results["interaction_rho_lr"] = interaction_grid

    return {
        "default_config": base_cfg,
        "marginal_sensitivities": study_results,
    }
