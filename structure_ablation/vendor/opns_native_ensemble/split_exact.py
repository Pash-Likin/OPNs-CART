"""
Exact Split Search for OPNs Trees
Per Section 5.4, 7.1, 7.2 of OPNs_Ensemble_Native_Full_Goal_Plan_v2.md.
"""

from typing import List, Optional, Tuple
import numpy as np
from .encoding import FeatureCandidate
from .statistics import (
    compute_node_weight_and_class_counts,
    compute_gini_impurity,
    compute_delta_gain,
)
from .decision_policy import balance_score, compare_split_candidates


def safe_threshold(left: float, right: float) -> float:
    """Stored <= threshold must satisfy left <= theta < right, even for adjacent floats."""
    if not np.isfinite(left) or not np.isfinite(right) or left >= right:
        raise ValueError("threshold endpoints must be finite and strictly increasing")
    midpoint = left / 2.0 + right / 2.0
    return float(midpoint if left <= midpoint < right else left)


def find_best_channel_threshold(
    channel_vals: np.ndarray,
    channel_active_mask: np.ndarray,
    effective_weights: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    parent_weight: float,
    parent_impurity: float,
    root_weight: float,
    min_leaf_weight: float = 1.0,
    audit=None,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Finds the optimal threshold theta for a single channel.
    Returns:
    - best_theta: float
    - best_delta: float (gain in this channel)
    - best_w_left: float
    - best_w_right: float
    Or None if no legal split is found.
    """
    # Active samples in this channel
    active_indices = np.where(channel_active_mask > 0.0)[0]
    if len(active_indices) < 2:
        return None

    vals = channel_vals[active_indices]
    weights = effective_weights[active_indices]
    labels = y[active_indices]

    # Sort by feature value
    sort_idx = np.argsort(vals)
    sorted_vals = vals[sort_idx]
    sorted_weights = weights[sort_idx]
    sorted_labels = labels[sort_idx]

    # Cumulative class weights for left child
    total_w = np.sum(sorted_weights)
    if total_w < 2 * min_leaf_weight:
        return None

    # Track class counts
    class_totals = np.bincount(sorted_labels, weights=sorted_weights, minlength=n_classes)

    left_class_counts = np.zeros(n_classes, dtype=np.float64)
    left_w = 0.0

    best_delta = -np.inf
    best_theta: Optional[float] = None
    best_w_left = 0.0
    best_w_right = 0.0

    # Scan adjacent splits
    n_active = len(sorted_vals)
    for i in range(n_active - 1):
        c = sorted_labels[i]
        w = sorted_weights[i]
        left_w += w
        left_class_counts[c] += w

        # Skip duplicate values
        if sorted_vals[i] == sorted_vals[i + 1]:
            continue

        if audit is not None:
            audit['threshold_evaluations'] += 1

        right_w = total_w - left_w
        if left_w < min_leaf_weight or right_w < min_leaf_weight:
            continue

        # Left impurity
        left_p = left_class_counts / left_w
        left_gini = max(0.0, 1.0 - np.sum(left_p**2))

        # Right impurity
        right_class_counts = class_totals - left_class_counts
        right_p = right_class_counts / right_w
        right_gini = max(0.0, 1.0 - np.sum(right_p**2))

        # Delta gain
        delta = (
            parent_weight * parent_impurity - left_w * left_gini - right_w * right_gini
        ) / max(root_weight, 1e-12)

        if delta > best_delta + 1e-12:
            best_delta = delta
            best_theta = safe_threshold(sorted_vals[i], sorted_vals[i + 1])
            best_w_left = left_w
            best_w_right = right_w

    if best_theta is None:
        return None

    return (best_theta, best_delta, best_w_left, best_w_right)


class SplitResultRF:
    __slots__ = (
        "candidate_id",
        "theta_p",
        "theta_q",
        "delta_p",
        "delta_q",
        "balance_gain",
        "default_p",
        "default_q",
    )

    def __init__(
        self,
        candidate_id: int,
        theta_p: float,
        theta_q: float,
        delta_p: float,
        delta_q: float,
        balance_gain: float,
    ) -> None:
        self.candidate_id = candidate_id
        self.theta_p = theta_p
        self.theta_q = theta_q
        self.delta_p = delta_p
        self.delta_q = delta_q
        self.balance_gain = balance_gain
        self.default_p = "right"
        self.default_q = "right"


def find_best_rf_split(
    candidates: List[FeatureCandidate],
    Z_scaled: np.ndarray,
    M_node: np.ndarray,
    effective_weights: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    W_parent: np.ndarray,
    I_parent: np.ndarray,
    W_root: np.ndarray,
    min_leaf_weight: float = 1.0,
    audit=None,
) -> Optional[SplitResultRF]:
    """
    Evaluates candidates to find optimal paired threshold (theta_p, theta_q)
    maximizing Balance(Delta_gain) under synchronous leaf legality.
    """
    best_result: Optional[SplitResultRF] = None

    for cand in candidates:
        A_vals = cand.compute(Z_scaled)

        # Optimize channel p
        res_p = find_best_channel_threshold(
            channel_vals=A_vals[:, 0],
            channel_active_mask=M_node[:, 0],
            effective_weights=effective_weights,
            y=y,
            n_classes=n_classes,
            parent_weight=W_parent[0],
            parent_impurity=I_parent[0],
            root_weight=W_root[0],
            min_leaf_weight=min_leaf_weight,
            audit=audit,
        )
        if res_p is None:
            continue

        # Optimize channel q
        res_q = find_best_channel_threshold(
            channel_vals=A_vals[:, 1],
            channel_active_mask=M_node[:, 1],
            effective_weights=effective_weights,
            y=y,
            n_classes=n_classes,
            parent_weight=W_parent[1],
            parent_impurity=I_parent[1],
            root_weight=W_root[1],
            min_leaf_weight=min_leaf_weight,
            audit=audit,
        )
        if res_q is None:
            continue

        theta_p, delta_p, _, _ = res_p
        theta_q, delta_q, _, _ = res_q

        gain_bal = balance_score(delta_p, delta_q)
        if gain_bal <= 0.0:
            continue

        cand_result = SplitResultRF(
            candidate_id=cand.candidate_id,
            theta_p=theta_p,
            theta_q=theta_q,
            delta_p=delta_p,
            delta_q=delta_q,
            balance_gain=gain_bal,
        )

        if best_result is None:
            best_result = cand_result
        else:
            is_better = compare_split_candidates(
                score_a=cand_result.balance_gain,
                candidate_id_a=cand_result.candidate_id,
                theta_p_a=cand_result.theta_p,
                theta_q_a=cand_result.theta_q,
                score_b=best_result.balance_gain,
                candidate_id_b=best_result.candidate_id,
                theta_p_b=best_result.theta_p,
                theta_q_b=best_result.theta_q,
            )
            if is_better:
                best_result = cand_result

    return best_result


class SplitResultGBDT:
    __slots__ = (
        "candidate_id",
        "theta_p",
        "theta_q",
        "gain_p",
        "gain_q",
        "balance_gain",
        "default_p",
        "default_q",
    )

    def __init__(
        self,
        candidate_id: int,
        theta_p: float,
        theta_q: float,
        gain_p: float,
        gain_q: float,
        balance_gain: float,
    ) -> None:
        self.candidate_id = candidate_id
        self.theta_p = theta_p
        self.theta_q = theta_q
        self.gain_p = gain_p
        self.gain_q = gain_q
        self.balance_gain = balance_gain
        self.default_p = "right"
        self.default_q = "right"


def find_best_channel_gbdt_threshold(
    channel_vals: np.ndarray,
    channel_active_mask: np.ndarray,
    g_channel: np.ndarray,
    h_channel: np.ndarray,
    parent_score: float,
    l2_lambda: float,
    gamma: float,
    min_child_weight: float = 1.0,
    audit=None,
) -> Optional[Tuple[float, float]]:
    """
    Finds optimal threshold theta for GBDT in a single channel.
    Returns (best_theta, best_gain) or None.
    """
    active_idx = np.where(channel_active_mask > 0.0)[0]
    if len(active_idx) < 2:
        return None

    vals = channel_vals[active_idx]
    g_arr = g_channel[active_idx]
    h_arr = h_channel[active_idx]

    sort_idx = np.argsort(vals)
    sorted_vals = vals[sort_idx]
    sorted_g = g_arr[sort_idx]
    sorted_h = h_arr[sort_idx]

    total_g = np.sum(sorted_g)
    total_h = np.sum(sorted_h)

    if total_h < 2 * min_child_weight:
        return None

    left_g = 0.0
    left_h = 0.0
    best_gain = -np.inf
    best_theta: Optional[float] = None

    n_active = len(sorted_vals)
    for i in range(n_active - 1):
        left_g += sorted_g[i]
        left_h += sorted_h[i]

        if sorted_vals[i] == sorted_vals[i + 1]:
            continue

        if audit is not None:
            audit['threshold_evaluations'] += 1

        right_h = total_h - left_h
        if left_h < min_child_weight or right_h < min_child_weight:
            continue

        right_g = total_g - left_g

        score_left = 0.5 * (left_g**2) / (left_h + l2_lambda)
        score_right = 0.5 * (right_g**2) / (right_h + l2_lambda)

        gain = score_left + score_right - parent_score - gamma
        if gain > best_gain + 1e-12:
            best_gain = gain
            best_theta = safe_threshold(sorted_vals[i], sorted_vals[i + 1])

    if best_theta is None:
        return None

    return (best_theta, best_gain)


def find_best_gbdt_split(
    candidates: List[FeatureCandidate],
    Z_scaled: np.ndarray,
    M_node: np.ndarray,
    subsample_mask: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    G_parent: np.ndarray,
    H_parent: np.ndarray,
    l2_lambda: float,
    gamma: float,
    min_child_weight: float = 1.0,
    audit=None,
) -> Optional[SplitResultGBDT]:
    """
    Finds optimal paired threshold for GBDT node.
    """
    score_parent_p = 0.5 * (G_parent[0] ** 2) / (H_parent[0] + l2_lambda)
    score_parent_q = 0.5 * (G_parent[1] ** 2) / (H_parent[1] + l2_lambda)

    # Active mask factoring in row subsampling
    active_mask = M_node * subsample_mask[:, None]

    best_result: Optional[SplitResultGBDT] = None

    for cand in candidates:
        A_vals = cand.compute(Z_scaled)

        # Optimize channel p
        res_p = find_best_channel_gbdt_threshold(
            channel_vals=A_vals[:, 0],
            channel_active_mask=active_mask[:, 0],
            g_channel=g[:, 0],
            h_channel=h[:, 0],
            parent_score=score_parent_p,
            l2_lambda=l2_lambda,
            gamma=gamma,
            min_child_weight=min_child_weight,
            audit=audit,
        )
        if res_p is None:
            continue

        # Optimize channel q
        res_q = find_best_channel_gbdt_threshold(
            channel_vals=A_vals[:, 1],
            channel_active_mask=active_mask[:, 1],
            g_channel=g[:, 1],
            h_channel=h[:, 1],
            parent_score=score_parent_q,
            l2_lambda=l2_lambda,
            gamma=gamma,
            min_child_weight=min_child_weight,
            audit=audit,
        )
        if res_q is None:
            continue

        theta_p, gain_p = res_p
        theta_q, gain_q = res_q

        gain_bal = balance_score(gain_p, gain_q)
        if gain_bal <= 0.0:
            continue

        cand_result = SplitResultGBDT(
            candidate_id=cand.candidate_id,
            theta_p=theta_p,
            theta_q=theta_q,
            gain_p=gain_p,
            gain_q=gain_q,
            balance_gain=gain_bal,
        )

        if best_result is None:
            best_result = cand_result
        else:
            is_better = compare_split_candidates(
                score_a=cand_result.balance_gain,
                candidate_id_a=cand_result.candidate_id,
                theta_p_a=cand_result.theta_p,
                theta_q_a=cand_result.theta_q,
                score_b=best_result.balance_gain,
                candidate_id_b=best_result.candidate_id,
                theta_p_b=best_result.theta_p,
                theta_q_b=best_result.theta_q,
            )
            if is_better:
                best_result = cand_result

    return best_result

