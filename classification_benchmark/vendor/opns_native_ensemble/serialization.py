"""
Model Serialization and Roundtrip Persistence for OPNs Ensembles
Per Section 10, 11 of OPNs_Ensemble_Native_Full_Goal_Plan_v2.md.
"""

import json
from typing import Any, Dict, List, Optional
import numpy as np
from .native_tree import NativeOPNsNode, NativeOPNsTree
from .native_forest import NativeOPNsRandomForestClassifier
from .preprocessing import NativeOPNsPreprocessor
from .encoding import FeatureBank


def _node_to_dict(node: Optional[NativeOPNsNode]) -> Optional[Dict[str, Any]]:
    if node is None:
        return None
    d: Dict[str, Any] = {
        "node_id": node.node_id,
        "depth": node.depth,
        "is_leaf": node.is_leaf,
        "candidate_id": node.candidate_id,
        "theta_p": node.theta_p,
        "theta_q": node.theta_q,
        "default_p": node.default_p,
        "default_q": node.default_q,
    }
    if node.leaf_probs is not None:
        d["leaf_probs"] = node.leaf_probs.tolist()
    if node.leaf_weights is not None:
        d["leaf_weights"] = node.leaf_weights.tolist()
    if not node.is_leaf:
        d["left_child"] = _node_to_dict(node.left_child)
        d["right_child"] = _node_to_dict(node.right_child)
    return d


def _dict_to_node(d: Optional[Dict[str, Any]]) -> Optional[NativeOPNsNode]:
    if d is None:
        return None
    node = NativeOPNsNode(
        node_id=d["node_id"],
        depth=d["depth"],
        is_leaf=d["is_leaf"],
        candidate_id=d.get("candidate_id"),
        theta_p=d.get("theta_p"),
        theta_q=d.get("theta_q"),
        default_p=d.get("default_p", "right"),
        default_q=d.get("default_q", "right"),
        leaf_probs=np.array(d["leaf_probs"], dtype=np.float64) if "leaf_probs" in d else None,
        leaf_weights=np.array(d["leaf_weights"], dtype=np.float64) if "leaf_weights" in d else None,
    )
    if not node.is_leaf:
        node.left_child = _dict_to_node(d.get("left_child"))
        node.right_child = _dict_to_node(d.get("right_child"))
    return node


def _tree_to_dict(tree):
    result = _node_to_dict(tree.root)
    result["tree_metadata"] = {
        "hist_cuts": None if tree.hist_cuts_ is None else {str(cid): [channel.tolist() for channel in channels] for cid, channels in tree.hist_cuts_.items()},
        "hist_searches": tree.hist_searches_,
        "candidate_log": tree.candidate_log_,
        "search_counters": tree.search_counters_,
    }
    return result


def _restore_tree_metadata(tree, data):
    meta = data["tree_metadata"]
    tree.hist_cuts_ = None if meta["hist_cuts"] is None else {int(cid): [np.array(channel, dtype=np.float64) for channel in channels] for cid, channels in meta["hist_cuts"].items()}
    tree.hist_searches_ = meta["hist_searches"]
    tree.candidate_log_ = meta["candidate_log"]
    tree.search_counters_ = meta.get("search_counters", {'threshold_evaluations': 0})


def save_rf_model(model: NativeOPNsRandomForestClassifier, filepath: str) -> None:
    """Serializes NativeOPNsRandomForestClassifier to a JSON file."""
    data = {
        "model_type": "NativeOPNsRandomForestClassifier",
        "schema_version": "2.1.0",
        "feature_bank": model.feature_bank_.to_dict(),
        "params": {
            "n_estimators": model.n_estimators,
            "max_depth": model.max_depth,
            "min_samples_leaf": model.min_samples_leaf,
            "c_param": model.c_param,
            "rho_param": model.rho_param,
            "pair_pool_rule": model.pair_pool_rule,
            "random_state": model.random_state,
            "tree_method": model.tree_method,
            "max_bins": model.max_bins,
            "audit_trace": model.audit_trace,
        },
        "classes": model.classes_.tolist() if model.classes_ is not None else [],
        "n_classes": model.n_classes_,
        "n_features_in": model.n_features_in_,
        "preprocessor": {
            "with_mean": model.preprocessor_.with_mean,
            "with_std": model.preprocessor_.with_std,
            "preserve_missing": model.preprocessor_.preserve_missing,
            "medians": model.preprocessor_.medians_.tolist(),
            "means": model.preprocessor_.means_.tolist(),
            "stds": model.preprocessor_.stds_.tolist(),
            "n_features_in": model.preprocessor_.n_features_in_,
        }
        if model.preprocessor_ is not None
        else None,
        "trees": [_tree_to_dict(tree) for tree in model.trees_],
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_rf_model(filepath: str) -> NativeOPNsRandomForestClassifier:
    """Loads NativeOPNsRandomForestClassifier from a JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    if data.get("schema_version") != "2.1.0":
        raise ValueError(f"Incompatible schema version: {data.get('schema_version')}")
    if data.get("model_type") != "NativeOPNsRandomForestClassifier":
        raise ValueError(f"Unexpected model type: {data.get('model_type')}")

    params = data["params"]
    model = NativeOPNsRandomForestClassifier(**params)
    model.classes_ = np.array(data["classes"])
    model.n_classes_ = data["n_classes"]
    model.n_features_in_ = data["n_features_in"]

    prep_data = data["preprocessor"]
    if prep_data is not None:
        prep = NativeOPNsPreprocessor(
            with_mean=prep_data["with_mean"], with_std=prep_data["with_std"], preserve_missing=prep_data["preserve_missing"]
        )
        prep.medians_ = np.array(prep_data["medians"], dtype=np.float64)
        prep.means_ = np.array(prep_data["means"], dtype=np.float64)
        prep.stds_ = np.array(prep_data["stds"], dtype=np.float64)
        prep.n_features_in_ = prep_data["n_features_in"]
        model.preprocessor_ = prep

    model.feature_bank_ = FeatureBank.from_dict(data["feature_bank"])

    model.trees_ = []
    for tree_dict in data["trees"]:
        tree = NativeOPNsTree(
            max_depth=model.max_depth,
            min_samples_leaf=model.min_samples_leaf,
            c_param=model.c_param,
            rho_param=model.rho_param,
            tree_method=model.tree_method,
            max_bins=model.max_bins,
        )
        tree.root = _dict_to_node(tree_dict)
        _restore_tree_metadata(tree, tree_dict)
        tree.n_classes_ = model.n_classes_
        model.trees_.append(tree)

    return model


def save_gbdt_model(model: Any, filepath: str) -> None:
    """Serializes NativeOPNsGBDTClassifier to a JSON file."""
    # Handle trees: List[NativeOPNsTree] or List[List[NativeOPNsTree]]
    serialized_trees = []
    if model.n_classes_ == 2:
        serialized_trees = [_tree_to_dict(tree) for tree in model.trees_]
    else:
        serialized_trees = [
            [_tree_to_dict(tree) for tree in round_trees]
            for round_trees in model.trees_
        ]

    data = {
        "model_type": "NativeOPNsGBDTClassifier",
        "schema_version": "2.1.0",
        "feature_bank": model.feature_bank_.to_dict(),
        "params": {
            "n_estimators": model.n_estimators,
            "learning_rate": model.learning_rate,
            "max_depth": model.max_depth,
            "l2_lambda": model.l2_lambda,
            "gamma": model.gamma,
            "subsample": model.subsample,
            "min_child_weight": model.min_child_weight,
            "c_param": model.c_param,
            "rho_param": model.rho_param,
            "early_stopping_rounds": model.early_stopping_rounds,
            "pair_pool_rule": model.pair_pool_rule,
            "random_state": model.random_state,
            "tree_method": model.tree_method,
            "max_bins": model.max_bins,
            "audit_trace": model.audit_trace,
        },
        "classes": model.classes_.tolist() if model.classes_ is not None else [],
        "n_classes": model.n_classes_,
        "n_features_in": model.n_features_in_,
        "base_margin": model.base_margin_.tolist() if model.base_margin_ is not None else None,
        "best_iteration": model.best_iteration_,
        "n_rounds_trained": model.n_rounds_trained_,
        "n_prediction_rounds": model.n_prediction_rounds_,
        "eval_metrics": model.eval_metrics_,
        "preprocessor": {
            "with_mean": model.preprocessor_.with_mean,
            "with_std": model.preprocessor_.with_std,
            "preserve_missing": model.preprocessor_.preserve_missing,
            "medians": model.preprocessor_.medians_.tolist(),
            "means": model.preprocessor_.means_.tolist(),
            "stds": model.preprocessor_.stds_.tolist(),
            "n_features_in": model.preprocessor_.n_features_in_,
        }
        if model.preprocessor_ is not None
        else None,
        "trees": serialized_trees,
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_gbdt_model(filepath: str) -> Any:
    """Loads NativeOPNsGBDTClassifier from a JSON file."""
    from .native_boost import NativeOPNsGBDTClassifier

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    if data.get("schema_version") != "2.1.0":
        raise ValueError(f"Incompatible schema version: {data.get('schema_version')}")
    if data.get("model_type") != "NativeOPNsGBDTClassifier":
        raise ValueError(f"Unexpected model type: {data.get('model_type')}")

    params = data["params"]
    model = NativeOPNsGBDTClassifier(**params)
    model.classes_ = np.array(data["classes"])
    model.n_classes_ = data["n_classes"]
    model.n_features_in_ = data["n_features_in"]
    model.best_iteration_ = data["best_iteration"]
    model.n_rounds_trained_ = data["n_rounds_trained"]
    model.n_prediction_rounds_ = data["n_prediction_rounds"]
    model.eval_metrics_ = data["eval_metrics"]
    if data.get("base_margin") is not None:
        model.base_margin_ = np.array(data["base_margin"], dtype=np.float64)

    prep_data = data["preprocessor"]
    if prep_data is not None:
        prep = NativeOPNsPreprocessor(
            with_mean=prep_data["with_mean"], with_std=prep_data["with_std"], preserve_missing=prep_data["preserve_missing"]
        )
        prep.medians_ = np.array(prep_data["medians"], dtype=np.float64)
        prep.means_ = np.array(prep_data["means"], dtype=np.float64)
        prep.stds_ = np.array(prep_data["stds"], dtype=np.float64)
        prep.n_features_in_ = prep_data["n_features_in"]
        model.preprocessor_ = prep

    model.feature_bank_ = FeatureBank.from_dict(data["feature_bank"])

    model.trees_ = []
    if model.n_classes_ == 2:
        for tree_dict in data["trees"]:
            tree = NativeOPNsTree(
                max_depth=model.max_depth,
                min_samples_leaf=model.min_child_weight,
                c_param=model.c_param,
                rho_param=model.rho_param,
                tree_method=model.tree_method,
                max_bins=model.max_bins,
            )
            tree.root = _dict_to_node(tree_dict)
            _restore_tree_metadata(tree, tree_dict)
            model.trees_.append(tree)
    else:
        for round_list in data["trees"]:
            round_trees = []
            for tree_dict in round_list:
                tree = NativeOPNsTree(
                    max_depth=model.max_depth,
                    min_samples_leaf=model.min_child_weight,
                    c_param=model.c_param,
                    rho_param=model.rho_param,
                    tree_method=model.tree_method,
                    max_bins=model.max_bins,
                )
                tree.root = _dict_to_node(tree_dict)
                _restore_tree_metadata(tree, tree_dict)
                round_trees.append(tree)
            model.trees_.append(round_trees)

    return model

