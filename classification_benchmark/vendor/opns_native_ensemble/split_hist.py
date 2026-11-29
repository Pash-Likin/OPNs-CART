"""
OPNs CPU Histogram Splitting and Missing Value Handling
Per Section 10 of OPNs_Ensemble_Native_Full_Goal_Plan_v2.md.
"""

from typing import List, Optional, Tuple
import numpy as np
from .encoding import FeatureCandidate
from .decision_policy import balance_score, compare_split_candidates
from .split_exact import safe_threshold, SplitResultRF, SplitResultGBDT


class ChannelHistogram:
    """
    Histogram for a single spectral channel.
    Stores bin cuts, cumulative G/H or class counts, and supports O(1) histogram subtraction.
    """

    def __init__(self, bin_cuts: np.ndarray) -> None:
        self.bin_cuts = bin_cuts.astype(np.float64)  # length B-1
        self.n_bins = len(bin_cuts) + 1
        self.g_bins = np.zeros(self.n_bins, dtype=np.float64)
        self.h_bins = np.zeros(self.n_bins, dtype=np.float64)
        self.missing_g = 0.0
        self.missing_h = 0.0

    def copy(self) -> "ChannelHistogram":
        hist = ChannelHistogram(self.bin_cuts)
        hist.g_bins = self.g_bins.copy()
        hist.h_bins = self.h_bins.copy()
        hist.missing_g = self.missing_g
        hist.missing_h = self.missing_h
        return hist

    def subtract(self, other: "ChannelHistogram") -> "ChannelHistogram":
        """
        Histogram subtraction: Child_R = Parent - Child_L.
        """
        if not np.array_equal(self.bin_cuts, other.bin_cuts):
            raise ValueError("histogram subtraction requires identical channel cuts")
        res = ChannelHistogram(self.bin_cuts)
        res.g_bins = self.g_bins - other.g_bins
        diff = self.h_bins - other.h_bins
        tolerance = 1e-12 * max(1.0, float(np.max(self.h_bins)))
        if np.any(diff < -tolerance) or self.missing_h - other.missing_h < -tolerance:
            raise ValueError("histogram child mass exceeds parent mass")
        res.h_bins = np.maximum(0.0, diff)
        res.missing_g = self.missing_g - other.missing_g
        res.missing_h = max(0.0, self.missing_h - other.missing_h)
        return res


def build_channel_cuts(values: np.ndarray, max_bins: int = 64) -> np.ndarray:
    """
    Computes quantile bin cuts for valid (non-NaN) values in a single channel.
    Returns array of cut points (length <= max_bins - 1).
    """
    if max_bins < 2 or int(max_bins) != max_bins or np.any(np.isinf(values)):
        raise ValueError("max_bins must be >=2 and values must have no infinity")
    valid = values[~np.isnan(values)]
    if len(valid) == 0:
        return np.array([], dtype=np.float64)

    unique_vals = np.unique(valid)
    if len(unique_vals) <= max_bins:
        # Midpoints between unique values
        if len(unique_vals) <= 1:
            return np.array([], dtype=np.float64)
        return np.array([safe_threshold(a, b) for a, b in zip(unique_vals[:-1], unique_vals[1:])])

    # Select observed quantile endpoints; avoids overflow in interpolated quantiles.
    ordered = np.sort(valid)
    indices = np.ceil(np.arange(1, max_bins) * len(ordered) / max_bins).astype(int) - 1
    cuts = ordered[indices]
    return np.unique(cuts)


def build_histogram_from_samples(
    values: np.ndarray,
    active_mask: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    cuts: np.ndarray,
) -> ChannelHistogram:
    """
    Builds ChannelHistogram for active samples.
    Handles NaN missing values by accumulating into missing_g and missing_h.
    """
    if not np.all(np.isfinite(g)) or not np.all(np.isfinite(h)) or np.any(h < 0) or np.any(np.isinf(values)):
        raise ValueError("histogram statistics must be finite with nonnegative Hessian")
    hist = ChannelHistogram(cuts)
    active_idx = np.where(active_mask > 0.0)[0]
    if len(active_idx) == 0:
        return hist

    vals = values[active_idx]
    g_arr = g[active_idx]
    h_arr = h[active_idx]

    # Partition missing vs valid
    nan_mask = np.isnan(vals)
    if np.any(nan_mask):
        hist.missing_g = np.sum(g_arr[nan_mask])
        hist.missing_h = np.sum(h_arr[nan_mask])

    valid_mask = ~nan_mask
    if not np.any(valid_mask):
        return hist

    valid_vals = vals[valid_mask]
    valid_g = g_arr[valid_mask]
    valid_h = h_arr[valid_mask]

    bin_indices = np.searchsorted(cuts, valid_vals, side="left")
    # Accumulate into bins
    np.add.at(hist.g_bins, bin_indices, valid_g)
    np.add.at(hist.h_bins, bin_indices, valid_h)

    return hist


def find_best_channel_hist_threshold(
    hist: ChannelHistogram,
    parent_score: float,
    l2_lambda: float,
    gamma: float,
    min_child_weight: float = 1.0,
    audit=None,
) -> Optional[Tuple[float, float, str]]:
    """
    Scans histogram bins and missing direction.
    Missing direction: 'left' or 'right'.
    Returns (best_threshold, best_gain, missing_dir) or None.
    """
    total_g = np.sum(hist.g_bins) + hist.missing_g
    total_h = np.sum(hist.h_bins) + hist.missing_h

    if total_h < 2 * min_child_weight:
        return None

    best_gain = -np.inf
    best_thresh: Optional[float] = None
    best_dir = "left"

    cum_g = 0.0
    cum_h = 0.0

    # Scan cuts
    for b in range(len(hist.bin_cuts)):
        if audit is not None:
            audit['threshold_evaluations'] += 2
        cum_g += hist.g_bins[b]
        cum_h += hist.h_bins[b]

        thresh = hist.bin_cuts[b]

        # Case 1: Missing goes to Left
        left_g_1 = cum_g + hist.missing_g
        left_h_1 = cum_h + hist.missing_h
        right_g_1 = total_g - left_g_1
        right_h_1 = total_h - left_h_1

        if left_h_1 >= min_child_weight and right_h_1 >= min_child_weight:
            s_left = 0.5 * (left_g_1**2) / (left_h_1 + l2_lambda)
            s_right = 0.5 * (right_g_1**2) / (right_h_1 + l2_lambda)
            gain_1 = s_left + s_right - parent_score - gamma
            if gain_1 > best_gain + 1e-12:
                best_gain = gain_1
                best_thresh = thresh
                best_dir = "left"

        # Case 2: Missing goes to Right
        left_g_2 = cum_g
        left_h_2 = cum_h
        right_g_2 = total_g - left_g_2
        right_h_2 = total_h - left_h_2

        if left_h_2 >= min_child_weight and right_h_2 >= min_child_weight:
            s_left = 0.5 * (left_g_2**2) / (left_h_2 + l2_lambda)
            s_right = 0.5 * (right_g_2**2) / (right_h_2 + l2_lambda)
            gain_2 = s_left + s_right - parent_score - gamma
            if gain_2 > best_gain + 1e-12:
                best_gain = gain_2
                best_thresh = thresh
                best_dir = "right"

    if best_thresh is None:
        return None

    return (best_thresh, best_gain, best_dir)


def fit_paired_cuts(Z, bank, training_weights, max_bins):
    """Cuts depend solely on finite features of positive-weight training rows."""
    result = {}
    for candidate in bank.candidates:
        values = candidate.compute(Z)[training_weights > 0]
        channels = []
        for ch in range(2):
            channel = values[:, ch]
            cuts = build_channel_cuts(channel, max_bins)
            # Include a finite-vs-missing boundary, even for a constant valid column.
            finite = channel[np.isfinite(channel)]
            if np.any(np.isnan(channel)) and len(finite):
                cuts = np.unique(np.append(cuts, np.max(finite)))
            channels.append(cuts)
        result[candidate.candidate_id] = channels
    return result


def _hist_rf_channel(values, mask, weights, y, K, cuts, parent_weight, impurity, root_weight, minimum, audit=None):
    valid = (mask > 0) & np.isfinite(values)
    missing = (mask > 0) & np.isnan(values)
    bins = np.searchsorted(cuts, values[valid], side="left")
    counts = np.zeros((len(cuts) + 1, K))
    np.add.at(counts, (bins, y[valid]), weights[valid])
    missing_counts = np.bincount(y[missing], weights=weights[missing], minlength=K)
    totals = counts.sum(axis=0) + missing_counts
    prefix = np.cumsum(counts, axis=0)
    best = None
    for b, theta in enumerate(cuts):
        for direction in ("left", "right"):
            if audit is not None:
                audit['threshold_evaluations'] += 1
            left = prefix[b] + (missing_counts if direction == "left" else 0)
            right = totals - left
            wl, wr = left.sum(), right.sum()
            if wl < minimum or wr < minimum:
                continue
            il = max(0., 1. - np.sum((left / wl) ** 2))
            ir = max(0., 1. - np.sum((right / wr) ** 2))
            gain = (parent_weight * impurity - wl * il - wr * ir) / root_weight
            if best is None or gain > best[1] + 1e-12:
                best = (float(theta), float(gain), direction)
    return best


def _prefer(result, current):
    return current is None or compare_split_candidates(result.balance_gain, result.candidate_id, result.theta_p, result.theta_q, current.balance_gain, current.candidate_id, current.theta_p, current.theta_q)


def find_best_rf_hist_split(candidates, Z_scaled, M_node, effective_weights, y, n_classes, W_parent, I_parent, W_root, min_leaf_weight=1., *, cuts, audit=None):
    if not np.all(np.isfinite(effective_weights)) or np.any(effective_weights < 0):
        raise ValueError("hist RF weights must be finite and nonnegative")
    best = None
    for cand in candidates:
        values = cand.compute(Z_scaled)
        channel_results = [_hist_rf_channel(values[:, ch], M_node[:, ch], effective_weights, y, n_classes, cuts[cand.candidate_id][ch], W_parent[ch], I_parent[ch], W_root[ch], min_leaf_weight, audit) for ch in range(2)]
        if any(item is None for item in channel_results):
            continue
        p, q = channel_results
        gain = balance_score(p[1], q[1])
        if gain <= 0:
            continue
        result = SplitResultRF(cand.candidate_id, p[0], q[0], p[1], q[1], gain)
        result.default_p, result.default_q = p[2], q[2]
        if _prefer(result, best):
            best = result
    return best


def find_best_gbdt_hist_split(candidates, Z_scaled, M_node, subsample_mask, g, h, G_parent, H_parent, l2_lambda, gamma, min_child_weight=1., *, cuts, audit=None):
    active = M_node * subsample_mask[:, None]
    best = None
    for cand in candidates:
        values = cand.compute(Z_scaled)
        channel_results = []
        for ch in range(2):
            hist = build_histogram_from_samples(values[:, ch], active[:, ch], g[:, ch], h[:, ch], cuts[cand.candidate_id][ch])
            parent_score = .5 * G_parent[ch] ** 2 / (H_parent[ch] + l2_lambda)
            channel_results.append(find_best_channel_hist_threshold(hist, parent_score, l2_lambda, gamma, min_child_weight, audit))
        if any(item is None for item in channel_results):
            continue
        p, q = channel_results
        gain = balance_score(p[1], q[1])
        if gain <= 0:
            continue
        result = SplitResultGBDT(cand.candidate_id, p[0], q[0], p[1], q[1], gain)
        result.default_p, result.default_q = p[2], q[2]
        if _prefer(result, best):
            best = result
    return best
