"""
OPNs Paired Idempotent Mask Routing
Per Section 5.2 of spec/routing_contract.md.
"""

from typing import Tuple
import numpy as np
from .algebra.base import OPNsTensor


def compute_split_masks(
    M_parent: np.ndarray,
    A_values: np.ndarray,
    theta_p: float,
    theta_q: float,
    default_p: str = "right",
    default_q: str = "right",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes left and right child arrival masks using paired idempotent mask routing.

    Parameters:
    - M_parent: [N, 2] parent arrival mask in {0, 1}^2
    - A_values: [N, 2] spectral coordinates of chosen feature candidate
    - theta_p: scalar threshold for channel p
    - theta_q: scalar threshold for channel q

    Returns:
    - M_left: [N, 2]
    - M_right: [N, 2]
    """
    if M_parent.shape[1] != 2 or A_values.shape[1] != 2:
        raise ValueError("Inputs must have last dimension 2 for spectral channels.")

    # Indicator condition per channel
    left_cond_p = A_values[:, 0] <= theta_p
    left_cond_q = A_values[:, 1] <= theta_q
    if default_p not in {"left", "right"} or default_q not in {"left", "right"}:
        raise ValueError("missing direction must be left or right")
    left_cond_p = np.where(np.isnan(A_values[:, 0]), default_p == "left", left_cond_p)
    left_cond_q = np.where(np.isnan(A_values[:, 1]), default_q == "left", left_cond_q)

    M_left = np.empty_like(M_parent)
    M_left[:, 0] = M_parent[:, 0] * left_cond_p.astype(np.float64)
    M_left[:, 1] = M_parent[:, 1] * left_cond_q.astype(np.float64)

    M_right = np.empty_like(M_parent)
    M_right[:, 0] = M_parent[:, 0] * (~left_cond_p).astype(np.float64)
    M_right[:, 1] = M_parent[:, 1] * (~left_cond_q).astype(np.float64)

    return M_left, M_right


def verify_mask_conservation(
    M_parent: np.ndarray, M_left: np.ndarray, M_right: np.ndarray
) -> bool:
    """
    Verifies that M_left + M_right == M_parent and M_left * M_right == ZERO.
    """
    sum_ok = np.allclose(M_left + M_right, M_parent)
    prod_ok = np.allclose(M_left * M_right, 0.0)
    return bool(sum_ok and prod_ok)
