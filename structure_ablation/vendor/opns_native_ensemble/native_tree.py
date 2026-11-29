"""
OPNs Native Tree Architecture
Per Section 5 and 7 of OPNs_Ensemble_Native_Full_Goal_Plan_v2.md.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from .encoding import FeatureBank, FeatureCandidate
from .routing import compute_split_masks
from .statistics import (
    compute_node_weight_and_class_counts,
    compute_gini_impurity,
)
from .split_exact import find_best_rf_split, find_best_gbdt_split
from .split_hist import find_best_rf_hist_split, find_best_gbdt_hist_split, fit_paired_cuts


class NativeOPNsNode:
    """
    Physical tree node in OPNs shared topology.
    Contains paired threshold (theta_p, theta_q), candidate index,
    and paired leaf probabilities P_vc [n_classes, 2] if leaf.
    """

    def __init__(
        self,
        node_id: int,
        depth: int,
        is_leaf: bool = False,
        candidate_id: Optional[int] = None,
        theta_p: Optional[float] = None,
        theta_q: Optional[float] = None,
        leaf_probs: Optional[np.ndarray] = None,
        leaf_weights: Optional[np.ndarray] = None,
        default_p: str = "right",
        default_q: str = "right",
    ) -> None:
        self.node_id = node_id
        self.depth = depth
        self.is_leaf = is_leaf
        self.candidate_id = candidate_id
        self.theta_p = theta_p
        self.theta_q = theta_q
        self.leaf_probs = leaf_probs  # [n_classes, 2] for RF
        self.leaf_weights = leaf_weights  # [2] for GBDT
        self.default_p = default_p
        self.default_q = default_q
        self.left_child: Optional["NativeOPNsNode"] = None
        self.right_child: Optional["NativeOPNsNode"] = None


class NativeOPNsTree:
    """
    Single decision tree with shared structure and paired idempotent mask routing.
    """

    def __init__(
        self,
        max_depth: Optional[int] = None,
        min_samples_leaf: float = 1.0,
        c_param: int = 1,
        rho_param: float = 0.5,
        tree_method: str = "exact",
        max_bins: int = 64,
        audit_trace: bool = False,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = float(min_samples_leaf)
        self.c_param = c_param
        self.rho_param = rho_param
        if tree_method not in {"exact", "hist"} or max_bins < 2 or int(max_bins) != max_bins:
            raise ValueError("tree_method must be exact/hist and max_bins an integer >=2")
        self.tree_method = tree_method
        self.max_bins = max_bins
        self.audit_trace = audit_trace
        self.hist_cuts_ = None
        self.hist_searches_ = 0
        self.training_trace_ = []
        self.root: Optional[NativeOPNsNode] = None
        self.n_classes_: int = 2
        self.node_counter_: int = 0
        self.candidate_log_ = []
        self.search_counters_ = {'threshold_evaluations': 0}

    def fit_rf(
        self,
        Z_scaled: np.ndarray,
        y: np.ndarray,
        effective_weights: np.ndarray,
        feature_bank: FeatureBank,
        rng: np.random.Generator,
        hist_cuts=None,
    ) -> "NativeOPNsTree":
        self.n_classes_ = int(np.max(y)) + 1
        N = len(y)
        self.node_counter_ = 0
        self.candidate_log_ = []
        self.training_trace_ = []
        self.hist_searches_ = 0
        self.search_counters_ = {'threshold_evaluations': 0}
        if self.tree_method == "hist":
            self.hist_cuts_ = hist_cuts if hist_cuts is not None else fit_paired_cuts(Z_scaled, feature_bank, effective_weights, self.max_bins)

        # Root arrival mask is ONE = [N, 2] with all 1s
        M_root = np.ones((N, 2), dtype=np.float64)
        W_root, _ = compute_node_weight_and_class_counts(
            M_root, effective_weights, y, self.n_classes_
        )

        self.root = self._build_rf_node(
            Z_scaled=Z_scaled,
            y=y,
            effective_weights=effective_weights,
            feature_bank=feature_bank,
            M_node=M_root,
            W_root=W_root,
            depth=0,
            rng=rng,
        )
        return self

    def _sample_node_candidates(
        self, feature_bank: FeatureBank, rng: np.random.Generator
    ) -> List[FeatureCandidate]:
        """
        Samples candidate slot budget J per Section 5.1 of specification:
        J_target = max(2, ceil(c * sqrt(d_encoded)))
        K_pair = min(pool_size, J-1, max(1, floor(rho * J)))
        K_axis = J - K_pair (preserves at least one axis slot)
        """
        axis_candidates = [c for c in feature_bank.candidates if c.kind == "axis"]
        pair_candidates = [c for c in feature_bank.candidates if c.kind == "pair"]

        d_encoded = len(axis_candidates)
        J_target = max(2, int(np.ceil(self.c_param * np.sqrt(d_encoded))))
        J = min(J_target, feature_bank.total_candidates)

        if self.rho_param > 0 and pair_candidates and J >= 2:
            K_pair_target = max(1, int(np.floor(self.rho_param * J)))
            K_pair = min(len(pair_candidates), J - 1, K_pair_target)
            K_axis = min(len(axis_candidates), J - K_pair)
        else:
            K_pair = 0
            K_axis = min(len(axis_candidates), J)

        selected = []
        if K_axis > 0:
            idx = rng.choice(len(axis_candidates), size=K_axis, replace=False)
            selected.extend([axis_candidates[i] for i in idx])

        if K_pair > 0:
            idx = rng.choice(len(pair_candidates), size=K_pair, replace=False)
            selected.extend([pair_candidates[i] for i in idx])

        self.candidate_log_.append([c.candidate_id for c in selected])
        return selected

    def _build_rf_node(
        self,
        Z_scaled: np.ndarray,
        y: np.ndarray,
        effective_weights: np.ndarray,
        feature_bank: FeatureBank,
        M_node: np.ndarray,
        W_root: np.ndarray,
        depth: int,
        rng: np.random.Generator,
    ) -> NativeOPNsNode:
        node_id = self.node_counter_
        self.node_counter_ += 1

        W_node, N_node = compute_node_weight_and_class_counts(
            M_node, effective_weights, y, self.n_classes_
        )
        P_node, I_node = compute_gini_impurity(W_node, N_node)
        if self.audit_trace:
            self.training_trace_.append({"node_id": node_id, "depth": depth, "members": [np.flatnonzero((M_node[:, ch] > 0) & (effective_weights > 0)).tolist() for ch in range(2)], "mass": W_node.tolist(), "class_counts": N_node.tolist(), "probabilities": P_node.tolist(), "gini": I_node.tolist()})

        # Stopping condition checks
        is_pure = (I_node[0] == 0.0) and (I_node[1] == 0.0)
        reached_depth = (self.max_depth is not None) and (depth >= self.max_depth)
        too_small = (W_node[0] < 2 * self.min_samples_leaf) or (
            W_node[1] < 2 * self.min_samples_leaf
        )

        if is_pure or reached_depth or too_small:
            return NativeOPNsNode(
                node_id=node_id,
                depth=depth,
                is_leaf=True,
                leaf_probs=P_node,
            )

        # Sample candidate features
        candidate_subset = self._sample_node_candidates(feature_bank, rng)

        # Split search
        split_search = find_best_rf_split
        extra_args = {}
        if self.tree_method == "hist":
            split_search = find_best_rf_hist_split
            extra_args = {"cuts": self.hist_cuts_}
            self.hist_searches_ += 1
        split_res = split_search(
            candidates=candidate_subset,
            Z_scaled=Z_scaled,
            M_node=M_node,
            effective_weights=effective_weights,
            y=y,
            n_classes=self.n_classes_,
            W_parent=W_node,
            I_parent=I_node,
            W_root=W_root,
            min_leaf_weight=self.min_samples_leaf,
            audit=self.search_counters_,
            **extra_args,
        )

        if split_res is None:
            # No legal split found -> make leaf
            return NativeOPNsNode(
                node_id=node_id,
                depth=depth,
                is_leaf=True,
                leaf_probs=P_node,
            )

        # Compute child masks
        chosen_cand = feature_bank.get_candidate(split_res.candidate_id)
        A_vals = chosen_cand.compute(Z_scaled)
        M_left, M_right = compute_split_masks(
            M_parent=M_node,
            A_values=A_vals,
            theta_p=split_res.theta_p,
            theta_q=split_res.theta_q,
            default_p=split_res.default_p,
            default_q=split_res.default_q,
        )

        curr_node = NativeOPNsNode(
            node_id=node_id,
            depth=depth,
            is_leaf=False,
            candidate_id=split_res.candidate_id,
            theta_p=split_res.theta_p,
            theta_q=split_res.theta_q,
            default_p=split_res.default_p,
            default_q=split_res.default_q,
        )

        curr_node.left_child = self._build_rf_node(
            Z_scaled=Z_scaled,
            y=y,
            effective_weights=effective_weights,
            feature_bank=feature_bank,
            M_node=M_left,
            W_root=W_root,
            depth=depth + 1,
            rng=rng,
        )
        curr_node.right_child = self._build_rf_node(
            Z_scaled=Z_scaled,
            y=y,
            effective_weights=effective_weights,
            feature_bank=feature_bank,
            M_node=M_right,
            W_root=W_root,
            depth=depth + 1,
            rng=rng,
        )

        return curr_node

    def predict_tree_proba(
        self, Z_scaled: np.ndarray, feature_bank: FeatureBank
    ) -> np.ndarray:
        """
        Predicts OPNs probability array [N, n_classes, 2] for input samples.
        Channel p routes along theta_p to leaf v_p,
        Channel q routes along theta_q to leaf v_q.
        """
        N = len(Z_scaled)
        P_out = np.zeros((N, self.n_classes_, 2), dtype=np.float64)

        for i in range(N):
            sample_row = Z_scaled[i : i + 1]

            # Route channel p (channel index 0)
            node = self.root
            while not node.is_leaf:
                cand = feature_bank.get_candidate(node.candidate_id)
                val_p = cand.compute(sample_row)[0, 0]
                if (node.default_p == "left") if np.isnan(val_p) else (val_p <= node.theta_p):
                    node = node.left_child
                else:
                    node = node.right_child
            P_out[i, :, 0] = node.leaf_probs[:, 0]

            # Route channel q (channel index 1)
            node = self.root
            while not node.is_leaf:
                cand = feature_bank.get_candidate(node.candidate_id)
                val_q = cand.compute(sample_row)[0, 1]
                if (node.default_q == "left") if np.isnan(val_q) else (val_q <= node.theta_q):
                    node = node.left_child
                else:
                    node = node.right_child
            P_out[i, :, 1] = node.leaf_probs[:, 1]

        return P_out

    def fit_gbdt(
        self,
        Z_scaled: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        subsample_mask: np.ndarray,
        feature_bank: FeatureBank,
        l2_lambda: float,
        gamma: float,
        rng: np.random.Generator,
        hist_cuts=None,
    ) -> "NativeOPNsTree":
        N = len(Z_scaled)
        self.node_counter_ = 0
        self.candidate_log_ = []
        self.training_trace_ = []
        self.hist_searches_ = 0
        self.search_counters_ = {'threshold_evaluations': 0}
        if self.tree_method == "hist":
            self.hist_cuts_ = hist_cuts if hist_cuts is not None else fit_paired_cuts(Z_scaled, feature_bank, subsample_mask, self.max_bins)

        M_root = np.ones((N, 2), dtype=np.float64)
        active_root = M_root * subsample_mask[:, None]
        G_root = np.sum(active_root * g, axis=0)
        H_root = np.sum(active_root * h, axis=0)

        self.root = self._build_gbdt_node(
            Z_scaled=Z_scaled,
            g=g,
            h=h,
            subsample_mask=subsample_mask,
            feature_bank=feature_bank,
            M_node=M_root,
            G_node=G_root,
            H_node=H_root,
            l2_lambda=l2_lambda,
            gamma=gamma,
            depth=0,
            rng=rng,
        )
        return self

    def _build_gbdt_node(
        self,
        Z_scaled: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        subsample_mask: np.ndarray,
        feature_bank: FeatureBank,
        M_node: np.ndarray,
        G_node: np.ndarray,
        H_node: np.ndarray,
        l2_lambda: float,
        gamma: float,
        depth: int,
        rng: np.random.Generator,
    ) -> NativeOPNsNode:
        node_id = self.node_counter_
        self.node_counter_ += 1

        # Newton leaf weight: w = -G / (H + lambda)
        w_p = -G_node[0] / (H_node[0] + l2_lambda)
        w_q = -G_node[1] / (H_node[1] + l2_lambda)
        leaf_weights = np.array([w_p, w_q], dtype=np.float64)
        if self.audit_trace:
            self.training_trace_.append({"node_id": node_id, "depth": depth, "members": [np.flatnonzero((M_node[:, ch] > 0) & (subsample_mask > 0) & (h[:, ch] > 0)).tolist() for ch in range(2)], "gradient_sum": G_node.tolist(), "hessian_sum": H_node.tolist(), "leaf_weights": leaf_weights.tolist()})

        reached_depth = (self.max_depth is not None) and (depth >= self.max_depth)
        too_small = (H_node[0] < 2 * self.min_samples_leaf) or (
            H_node[1] < 2 * self.min_samples_leaf
        )

        if reached_depth or too_small:
            return NativeOPNsNode(
                node_id=node_id,
                depth=depth,
                is_leaf=True,
                leaf_weights=leaf_weights,
            )

        candidate_subset = self._sample_node_candidates(feature_bank, rng)

        split_search = find_best_gbdt_split
        extra_args = {}
        if self.tree_method == "hist":
            split_search = find_best_gbdt_hist_split
            extra_args = {"cuts": self.hist_cuts_}
            self.hist_searches_ += 1
        split_res = split_search(
            candidates=candidate_subset,
            Z_scaled=Z_scaled,
            M_node=M_node,
            subsample_mask=subsample_mask,
            g=g,
            h=h,
            G_parent=G_node,
            H_parent=H_node,
            l2_lambda=l2_lambda,
            gamma=gamma,
            min_child_weight=self.min_samples_leaf,
            audit=self.search_counters_,
            **extra_args,
        )

        if split_res is None:
            return NativeOPNsNode(
                node_id=node_id,
                depth=depth,
                is_leaf=True,
                leaf_weights=leaf_weights,
            )

        chosen_cand = feature_bank.get_candidate(split_res.candidate_id)
        A_vals = chosen_cand.compute(Z_scaled)
        M_left, M_right = compute_split_masks(
            M_parent=M_node,
            A_values=A_vals,
            theta_p=split_res.theta_p,
            theta_q=split_res.theta_q,
            default_p=split_res.default_p,
            default_q=split_res.default_q,
        )

        active_left = M_left * subsample_mask[:, None]
        active_right = M_right * subsample_mask[:, None]

        G_left = np.sum(active_left * g, axis=0)
        H_left = np.sum(active_left * h, axis=0)
        G_right = np.sum(active_right * g, axis=0)
        H_right = np.sum(active_right * h, axis=0)

        curr_node = NativeOPNsNode(
            node_id=node_id,
            depth=depth,
            is_leaf=False,
            candidate_id=split_res.candidate_id,
            theta_p=split_res.theta_p,
            theta_q=split_res.theta_q,
            leaf_weights=leaf_weights,
            default_p=split_res.default_p,
            default_q=split_res.default_q,
        )

        curr_node.left_child = self._build_gbdt_node(
            Z_scaled=Z_scaled,
            g=g,
            h=h,
            subsample_mask=subsample_mask,
            feature_bank=feature_bank,
            M_node=M_left,
            G_node=G_left,
            H_node=H_left,
            l2_lambda=l2_lambda,
            gamma=gamma,
            depth=depth + 1,
            rng=rng,
        )
        curr_node.right_child = self._build_gbdt_node(
            Z_scaled=Z_scaled,
            g=g,
            h=h,
            subsample_mask=subsample_mask,
            feature_bank=feature_bank,
            M_node=M_right,
            G_node=G_right,
            H_node=H_right,
            l2_lambda=l2_lambda,
            gamma=gamma,
            depth=depth + 1,
            rng=rng,
        )

        return curr_node

    def predict_tree_weights(
        self, Z_scaled: np.ndarray, feature_bank: FeatureBank
    ) -> np.ndarray:
        """
        Predicts OPNs leaf weights [N, 2] for input samples.
        Channel p routes along theta_p to leaf v_p,
        Channel q routes along theta_q to leaf v_q.
        """
        N = len(Z_scaled)
        W_out = np.zeros((N, 2), dtype=np.float64)

        for i in range(N):
            sample_row = Z_scaled[i : i + 1]

            # Route channel p (index 0)
            node = self.root
            while not node.is_leaf:
                cand = feature_bank.get_candidate(node.candidate_id)
                val_p = cand.compute(sample_row)[0, 0]
                if (node.default_p == "left") if np.isnan(val_p) else (val_p <= node.theta_p):
                    node = node.left_child
                else:
                    node = node.right_child
            W_out[i, 0] = node.leaf_weights[0]

            # Route channel q (index 1)
            node = self.root
            while not node.is_leaf:
                cand = feature_bank.get_candidate(node.candidate_id)
                val_q = cand.compute(sample_row)[0, 1]
                if (node.default_q == "left") if np.isnan(val_q) else (val_q <= node.theta_q):
                    node = node.left_child
                else:
                    node = node.right_child
            W_out[i, 1] = node.leaf_weights[1]

        return W_out

