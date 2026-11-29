"""
Sampling Utilities for OPNs Ensembles
Per Section 7.1 and 8.2 of OPNs_Ensemble_Native_Full_Goal_Plan_v2.md.
"""

from typing import Optional, Tuple
import numpy as np


def generate_bootstrap_multiplicities(
    n_samples: int,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates shared bootstrap multiplicity array of shape [n_samples]
    and the out-of-bag (OOB) boolean mask [n_samples].
    """
    rng = np.random.default_rng(seed)
    sampled_indices = rng.choice(n_samples, size=n_samples, replace=True)
    counts = np.bincount(sampled_indices, minlength=n_samples)
    oob_mask = counts == 0
    return counts.astype(np.float64), oob_mask


def generate_subsample_mask(
    n_samples: int,
    subsample_ratio: float = 1.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generates row subsample binary mask for GBDT rounds.
    """
    if subsample_ratio >= 1.0:
        return np.ones(n_samples, dtype=np.float64)

    rng = np.random.default_rng(seed)
    n_select = max(1, int(round(n_samples * subsample_ratio)))
    selected = rng.choice(n_samples, size=n_select, replace=False)
    mask = np.zeros(n_samples, dtype=np.float64)
    mask[selected] = 1.0
    return mask
