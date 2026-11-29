"""
Evaluation Metrics and Benchmark Protocols
Per Section 14 of OPNs_Ensemble_Native_Full_Goal_Plan_v2.md.
"""

from typing import Any, Dict, List, Tuple
import numpy as np
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, log_loss
from .validation import probabilities


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    classes: np.ndarray = None,
) -> Dict[str, float]:
    """
    Computes external benchmark metrics:
    - balanced_accuracy (primary metric)
    - accuracy
    - macro_f1
    - log_loss
    """
    ba = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    checked = probabilities(y_proba)
    if classes is None:
        observed = np.unique(y_true)
        if len(observed) == checked.shape[1]:
            classes = observed
        elif np.issubdtype(observed.dtype, np.integer) and np.all(observed >= 0) and np.all(observed < checked.shape[1]):
            classes = np.arange(checked.shape[1])
        else:
            raise ValueError("supply training classes when validation omits arbitrary labels")
    ll = float(log_loss(y_true, y_proba, labels=classes))

    return {
        "balanced_accuracy": ba,
        "accuracy": acc,
        "macro_f1": f1,
        "log_loss": ll,
    }


def compute_channel_activity_metrics(
    model: Any,
    X: np.ndarray,
) -> Dict[str, float]:
    """
    Computes internal channel activity metrics per Section 18:
    - mean_channel_proba_diff: E[|P_p - P_q|]
    - route_divergence_rate: fraction of samples where p path and q path diverge
    """
    try:
        opns_proba = model.predict_opns_proba(X)
        P_data = opns_proba.data  # [N, K, 2]
        P_p = P_data[:, :, 0]
        P_q = P_data[:, :, 1]

        # Channel probability divergence
        diff = np.abs(P_p - P_q)
        mean_diff = float(np.mean(diff))
        max_diff = float(np.max(diff))

        # Channel discrete choice divergence
        choice_p = np.argmax(P_p, axis=-1)
        choice_q = np.argmax(P_q, axis=-1)
        divergence_rate = float(np.mean(choice_p != choice_q))

        return {
            "mean_channel_proba_diff": mean_diff,
            "max_channel_proba_diff": max_diff,
            "channel_choice_divergence_rate": divergence_rate,
        }
    except Exception as e:
        return {
            "mean_channel_proba_diff": 0.0,
            "max_channel_proba_diff": 0.0,
            "channel_choice_divergence_rate": 0.0,
            "note": str(e),
        }
