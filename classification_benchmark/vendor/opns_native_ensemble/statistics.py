"""
OPNs Tree Node Statistics, Impurity, and Gain
Per Section 7.1 of OPNs_Ensemble_Native_Full_Goal_Plan_v2.md.
"""

from typing import Tuple
import numpy as np


def compute_node_weight_and_class_counts(
    M_node: np.ndarray,
    effective_weights: np.ndarray,
    y: np.ndarray,
    n_classes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes node total weight W_v [2] and class-wise counts N_vc [n_classes, 2].

    Parameters:
    - M_node: [N, 2] sample arrival mask
    - effective_weights: [N] multiplicity * sample_weight
    - y: [N] integer class labels
    - n_classes: total number of distinct classes

    Returns:
    - W_v: [2] total weight in channel p and channel q
    - N_vc: [n_classes, 2] class counts in channel p and channel q
    """
    # U_iv = M_iv * iota(effective_w_i) -> shape [N, 2]
    U_node = M_node * effective_weights[:, None]

    # W_v = sum_i U_iv -> shape [2]
    W_v = np.sum(U_node, axis=0)

    # N_vc -> shape [n_classes, 2]
    N_vc = np.zeros((n_classes, 2), dtype=np.float64)
    for c in range(n_classes):
        mask_c = y == c
        if np.any(mask_c):
            N_vc[c] = np.sum(U_node[mask_c], axis=0)

    return W_v, N_vc


def compute_gini_impurity(
    W_v: np.ndarray,
    N_vc: np.ndarray,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes class probabilities P_vc [n_classes, 2] and Gini impurity I_v [2].
    I_v = ONE - sum_c (P_vc * P_vc)
    """
    W_p = W_v[0]
    W_q = W_v[1]

    if not np.all(np.isfinite(W_v)) or not np.all(np.isfinite(N_vc)) or W_p <= 0 or W_q <= 0:
        raise ValueError("each RF node channel must have finite positive mass")

    P_vc = np.empty_like(N_vc)
    P_vc[:, 0] = N_vc[:, 0] / W_p
    P_vc[:, 1] = N_vc[:, 1] / W_q

    # Gini per channel: 1 - sum(P^2)
    gini_p = 1.0 - np.sum(P_vc[:, 0] ** 2)
    gini_q = 1.0 - np.sum(P_vc[:, 1] ** 2)

    # Clean small numerical noise
    gini_p = max(0.0, gini_p)
    gini_q = max(0.0, gini_q)

    I_v = np.array([gini_p, gini_q], dtype=np.float64)
    return P_vc, I_v


def compute_delta_gain(
    W_parent: np.ndarray,
    I_parent: np.ndarray,
    W_L: np.ndarray,
    I_L: np.ndarray,
    W_R: np.ndarray,
    I_R: np.ndarray,
    W_root: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Computes root-normalized impurity reduction Delta_v [2]:
    Delta_v = (W_v * I_v - W_L * I_L - W_R * I_R) / W_root
    """
    delta_p = (
        (W_parent[0] * I_parent[0] - W_L[0] * I_L[0] - W_R[0] * I_R[0])
        / max(W_root[0], eps)
    )
    delta_q = (
        (W_parent[1] * I_parent[1] - W_L[1] * I_L[1] - W_R[1] * I_R[1])
        / max(W_root[1], eps)
    )
    return np.array([delta_p, delta_q], dtype=np.float64)
