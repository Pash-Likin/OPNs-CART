"""
OPNs Decision Policy and Balance Comparison
Per Section 6 of spec/scalar_boundary_allowlist.yaml and algebra_contract.md.
"""

from typing import Tuple
import numpy as np


def balance_score(gain_p: float, gain_q: float) -> float:
    """
    Evaluates symmetric linear aggregation Balance(Gain) = (gain_p + gain_q) / 2.0.
    """
    return (float(gain_p) + float(gain_q)) / 2.0


def compare_split_candidates(
    score_a: float,
    candidate_id_a: int,
    theta_p_a: float,
    theta_q_a: float,
    score_b: float,
    candidate_id_b: int,
    theta_p_b: float,
    theta_q_b: float,
    tol: float = 1e-12,
) -> bool:
    """
    Returns True if candidate A is strictly better than candidate B.
    Deterministic tie-breaking:
    1. Higher Balance score
    2. Lower candidate_id
    3. Lower theta_p, then lower theta_q
    """
    if score_a > score_b + tol:
        return True
    if score_b > score_a + tol:
        return False

    # Tie breaking
    if candidate_id_a < candidate_id_b:
        return True
    if candidate_id_a > candidate_id_b:
        return False

    if theta_p_a < theta_p_b - tol:
        return True
    if theta_p_a > theta_p_b + tol:
        return False

    return theta_q_a < theta_q_b
