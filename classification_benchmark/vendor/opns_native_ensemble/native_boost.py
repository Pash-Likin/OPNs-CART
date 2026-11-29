"""
Native OPNs Gradient Boosted Decision Tree (GBDT) Classifier
Per Section 8 and 9 of OPNs_Ensemble_Native_Full_Goal_Plan_v2.md.
Supports binary and multiclass classification with second-order OPNs Newton updates.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from .algebra.base import OPNsTensor, sigmoid_opns
from .encoding import FeatureBank
from .losses import binary_loss_and_derivatives, multiclass_loss_and_derivatives
from .native_tree import NativeOPNsTree
from .preprocessing import NativeOPNsPreprocessor
from .sampling import generate_subsample_mask
from .decision_policy import balance_score
from .validation import training_arrays, sample_weights, probabilities, tree_parameters
from .split_hist import fit_paired_cuts


class NativeOPNsGBDTClassifier:
    """
    Native OPNs GBDT Classifier.
    - Binary objective: OPNs softplus loss, sigmoid link, exact second-order Hessian.
    - Multiclass objective: OPNs softmax cross-entropy, diagonal upper-bound Hessian proxy hbar.
    - Newton leaf values: w* = -G / (H + lambda).
    - Shared topology with paired idempotent mask routing.
    - Native margin buffer update.
    """
    tree_type = NativeOPNsTree
    binary_objective = staticmethod(binary_loss_and_derivatives)
    multiclass_objective = staticmethod(multiclass_loss_and_derivatives)

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        l2_lambda: float = 1.0,
        gamma: float = 0.0,
        subsample: float = 1.0,
        min_child_weight: float = 1.0,
        c_param: int = 1,
        rho_param: float = 0.5,
        early_stopping_rounds: Optional[int] = None,
        pair_pool_rule: str = "min_2d_256_all_legal_pairs",
        random_state: Optional[int] = None,
        tree_method: str = "exact",
        max_bins: int = 64,
        audit_trace: bool = False,
    ) -> None:
        tree_parameters(n_estimators, max_depth, min_child_weight, c_param, rho_param)
        if not np.isfinite(l2_lambda) or l2_lambda <= 0.0:
            raise ValueError(f"l2_lambda must be strictly positive, got {l2_lambda}")
        if not np.isfinite(learning_rate) or learning_rate <= 0 or not np.isfinite(gamma) or gamma < 0:
            raise ValueError("learning_rate must be positive and gamma nonnegative, both finite")
        if not np.isfinite(subsample) or not 0 < subsample <= 1:
            raise ValueError("subsample must be in (0,1]")
        if early_stopping_rounds is not None and (early_stopping_rounds < 1 or int(early_stopping_rounds) != early_stopping_rounds):
            raise ValueError("early_stopping_rounds must be a positive integer")

        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.l2_lambda = float(l2_lambda)
        self.gamma = float(gamma)
        self.subsample = float(subsample)
        self.min_child_weight = float(min_child_weight)
        self.c_param = int(c_param)
        self.rho_param = float(rho_param)
        self.early_stopping_rounds = early_stopping_rounds
        self.pair_pool_rule = pair_pool_rule
        self.random_state = random_state
        if tree_method not in {"exact", "hist"} or max_bins < 2 or int(max_bins) != max_bins:
            raise ValueError("tree_method must be exact/hist and max_bins an integer >=2")
        self.tree_method = tree_method
        self.max_bins = int(max_bins)
        self.audit_trace = bool(audit_trace)
        self.hist_cuts_ = None
        self.round_activity_ = []

        self.preprocessor_: Optional[NativeOPNsPreprocessor] = None
        self.feature_bank_: Optional[FeatureBank] = None
        # For binary: List[NativeOPNsTree] (1 tree per round)
        # For multiclass: List[List[NativeOPNsTree]] (K trees per round)
        self.trees_: Union[List[NativeOPNsTree], List[List[NativeOPNsTree]]] = []
        self.base_margin_: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None
        self.n_classes_: int = 0
        self.n_features_in_: int = 0
        self.best_iteration_: int = 0
        self.eval_metrics_: List[Dict[str, float]] = []

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "NativeOPNsGBDTClassifier":
        X_arr, y_arr = training_arrays(X, y)

        self.classes_, y_encoded = np.unique(y_arr, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        if self.n_classes_ < 2:
            raise ValueError("classification requires at least two training classes")
        N, self.n_features_in_ = X_arr.shape

        weights = sample_weights(sample_weight, N)
        if self.early_stopping_rounds is not None and eval_set is None:
            raise ValueError("early stopping requires eval_set")

        # Preprocessing on training fold
        self.preprocessor_ = NativeOPNsPreprocessor(preserve_missing=self.tree_method == "hist")
        Z_scaled, _ = self.preprocessor_.fit_transform(X_arr)

        # Build feature bank
        self.feature_bank_ = FeatureBank(
            n_features=self.n_features_in_,
            pair_pool_rule=self.pair_pool_rule,
            seed=self.random_state,
        )
        self.hist_cuts_ = fit_paired_cuts(Z_scaled, self.feature_bank_, weights, self.max_bins) if self.tree_method == "hist" else None
        self.round_activity_ = []

        # Eval set preparation if provided
        Z_eval = None
        y_eval_enc = None
        if eval_set is not None:
            X_eval_raw, y_eval_raw = eval_set
            X_eval_arr, y_eval_arr = training_arrays(X_eval_raw, y_eval_raw)
            Z_eval, _ = self.preprocessor_.transform(X_eval_arr)
            class_map = {label: index for index, label in enumerate(self.classes_)}
            try:
                y_eval_enc = np.array([class_map[label] for label in y_eval_arr], dtype=np.int64)
            except KeyError as error:
                raise ValueError(f"validation contains unknown training class: {error.args[0]}") from error

        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        self.eval_metrics_ = []
        best_val_score = float("inf")
        rounds_no_improve = 0
        self.best_iteration_ = 0

        if self.n_classes_ == 2:
            self._fit_binary(
                Z_scaled=Z_scaled,
                y=y_encoded,
                weights=weights,
                Z_eval=Z_eval,
                y_eval=y_eval_enc,
                rng=rng,
            )
        else:
            self._fit_multiclass(
                Z_scaled=Z_scaled,
                y=y_encoded,
                weights=weights,
                Z_eval=Z_eval,
                y_eval=y_eval_enc,
                rng=rng,
            )

        self.n_rounds_trained_ = len(self.eval_metrics_) if eval_set is not None else len(self.trees_)
        if self.early_stopping_rounds is not None:
            self.trees_ = self.trees_[:self.best_iteration_ + 1]
        self.n_prediction_rounds_ = len(self.trees_)
        return self

    def _fit_binary(
        self,
        Z_scaled: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        Z_eval: Optional[np.ndarray],
        y_eval: Optional[np.ndarray],
        rng: np.random.Generator,
    ) -> None:
        N = len(y)
        # Prior class probability
        # Explicit prior clipping for classes with no positive weighted mass.
        p_prior = np.clip(np.sum(weights * (y == 1)) / np.sum(weights), 1e-4, 1.0 - 1e-4)
        base_logit = np.log(p_prior / (1.0 - p_prior))
        # Initial margin is diagonal iota(base_logit)
        self.base_margin_ = np.array([base_logit, base_logit], dtype=np.float64)

        F_curr = np.tile(self.base_margin_, (N, 1))  # [N, 2]

        F_eval = None
        if Z_eval is not None:
            N_eval = len(Z_eval)
            F_eval = np.tile(self.base_margin_, (N_eval, 1))

        best_val_loss = float("inf")
        rounds_no_improve = 0

        for t in range(self.n_estimators):
            round_seed = int(rng.integers(0, 2**31 - 1))
            round_rng = np.random.default_rng(round_seed)

            # 1. Compute loss, gradient, Hessian
            loss, g, h = self.binary_objective(F_curr, y, weights)
            if self.audit_trace:
                self.round_activity_.append({"round": t, "gradient_channel_difference": float(np.max(np.abs(g[:, 0] - g[:, 1]))), "hessian_channel_difference": float(np.max(np.abs(h[:, 0] - h[:, 1]))), "gradient": g.tolist(), "hessian": h.tolist()})

            # 2. Row subsampling
            sub_mask = generate_subsample_mask(
                N, subsample_ratio=self.subsample, seed=round_seed
            )

            # 3. Fit tree
            tree = self.tree_type(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_child_weight,
                c_param=self.c_param,
                rho_param=self.rho_param,
                tree_method=self.tree_method,
                max_bins=self.max_bins,
                audit_trace=self.audit_trace,
            )
            tree.fit_gbdt(
                Z_scaled=Z_scaled,
                g=g,
                h=h,
                subsample_mask=sub_mask,
                feature_bank=self.feature_bank_,
                l2_lambda=self.l2_lambda,
                gamma=self.gamma,
                rng=round_rng,
                hist_cuts=self.hist_cuts_,
            )
            self.trees_.append(tree)

            # 4. Native margin buffer update: F = F + eta * f_t
            tree_step = tree.predict_tree_weights(Z_scaled, self.feature_bank_)
            F_curr += self.learning_rate * tree_step

            # 5. Early stopping check
            if Z_eval is not None and y_eval is not None:
                tree_step_eval = tree.predict_tree_weights(Z_eval, self.feature_bank_)
                F_eval += self.learning_rate * tree_step_eval
                val_loss_raw, _, _ = self.binary_objective(
                    F_eval, y_eval, np.ones(len(y_eval))
                )
                val_loss_mean = np.mean(val_loss_raw, axis=0)  # [2]
                val_score = balance_score(val_loss_mean[0], val_loss_mean[1])
                self.eval_metrics_.append(
                    {"round": t, "val_loss_p": val_loss_mean[0], "val_loss_q": val_loss_mean[1], "val_score": val_score}
                )

                if val_score < best_val_loss - 1e-6:
                    best_val_loss = val_score
                    self.best_iteration_ = t
                    rounds_no_improve = 0
                else:
                    rounds_no_improve += 1
                    if (
                        self.early_stopping_rounds is not None
                        and rounds_no_improve >= self.early_stopping_rounds
                    ):
                        # Truncate trees to best_iteration_ + 1
                        self.trees_ = self.trees_[: self.best_iteration_ + 1]
                        break
            else:
                self.best_iteration_ = t

    def _fit_multiclass(
        self,
        Z_scaled: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        Z_eval: Optional[np.ndarray],
        y_eval: Optional[np.ndarray],
        rng: np.random.Generator,
    ) -> None:
        N = len(y)
        K = self.n_classes_

        prior = np.bincount(y, weights=weights, minlength=K) / np.sum(weights)
        prior = np.maximum(prior, 1e-4)
        prior /= np.sum(prior)
        base = np.log(prior)
        self.base_margin_ = np.repeat(base[:, None], 2, axis=1)
        F_curr = np.tile(self.base_margin_[None, :, :], (N, 1, 1))

        F_eval = None
        if Z_eval is not None:
            N_eval = len(Z_eval)
            F_eval = np.tile(self.base_margin_[None, :, :], (N_eval, 1, 1))

        best_val_loss = float("inf")
        rounds_no_improve = 0

        for t in range(self.n_estimators):
            round_seed = int(rng.integers(0, 2**31 - 1))
            round_rng = np.random.default_rng(round_seed)

            # Compute multiclass loss, gradient [N, K, 2], and Hessian upper bound [N, K, 2]
            loss, g, h_bar = self.multiclass_objective(F_curr, y, weights, K)
            if self.audit_trace:
                self.round_activity_.append({"round": t, "gradient_channel_difference": float(np.max(np.abs(g[:, :, 0] - g[:, :, 1]))), "hessian_channel_difference": float(np.max(np.abs(h_bar[:, :, 0] - h_bar[:, :, 1]))), "gradient": g.tolist(), "hessian_proxy": h_bar.tolist()})

            sub_mask = generate_subsample_mask(
                N, subsample_ratio=self.subsample, seed=round_seed
            )

            round_trees: List[NativeOPNsTree] = []
            for c in range(K):
                c_seed = int(round_rng.integers(0, 2**31 - 1))
                c_rng = np.random.default_rng(c_seed)

                tree = self.tree_type(
                    max_depth=self.max_depth,
                    min_samples_leaf=self.min_child_weight,
                    c_param=self.c_param,
                    rho_param=self.rho_param,
                    tree_method=self.tree_method,
                    max_bins=self.max_bins,
                    audit_trace=self.audit_trace,
                )
                tree.fit_gbdt(
                    Z_scaled=Z_scaled,
                    g=g[:, c, :],
                    h=h_bar[:, c, :],
                    subsample_mask=sub_mask,
                    feature_bank=self.feature_bank_,
                    l2_lambda=self.l2_lambda,
                    gamma=self.gamma,
                    rng=c_rng,
                    hist_cuts=self.hist_cuts_,
                )
                round_trees.append(tree)

                tree_step = tree.predict_tree_weights(Z_scaled, self.feature_bank_)
                F_curr[:, c, :] += self.learning_rate * tree_step

            self.trees_.append(round_trees)

            # Early stopping check
            if Z_eval is not None and y_eval is not None:
                for c in range(K):
                    eval_step = round_trees[c].predict_tree_weights(Z_eval, self.feature_bank_)
                    F_eval[:, c, :] += self.learning_rate * eval_step

                val_loss_raw, _, _ = self.multiclass_objective(
                    F_eval, y_eval, np.ones(len(y_eval)), K
                )
                val_loss_mean = np.mean(val_loss_raw, axis=0)  # [2]
                val_score = balance_score(val_loss_mean[0], val_loss_mean[1])
                self.eval_metrics_.append(
                    {"round": t, "val_loss_p": val_loss_mean[0], "val_loss_q": val_loss_mean[1], "val_score": val_score}
                )

                if val_score < best_val_loss - 1e-6:
                    best_val_loss = val_score
                    self.best_iteration_ = t
                    rounds_no_improve = 0
                else:
                    rounds_no_improve += 1
                    if (
                        self.early_stopping_rounds is not None
                        and rounds_no_improve >= self.early_stopping_rounds
                    ):
                        self.trees_ = self.trees_[: self.best_iteration_ + 1]
                        break
            else:
                self.best_iteration_ = t

    def predict_opns_margin(self, X: np.ndarray) -> np.ndarray:
        """
        Computes final margin F in OPNs:
        - Binary: [N, 2]
        - Multiclass: [N, K, 2]
        """
        if self.preprocessor_ is None or self.feature_bank_ is None or not self.trees_:
            raise RuntimeError("Model must be fitted before predict.")

        X_arr = np.asarray(X, dtype=np.float64)
        Z_scaled, _ = self.preprocessor_.transform(X_arr)
        N = len(Z_scaled)

        if self.n_classes_ == 2:
            F = np.tile(self.base_margin_, (N, 1))
            for tree in self.trees_:
                F += self.learning_rate * tree.predict_tree_weights(Z_scaled, self.feature_bank_)
            return F
        else:
            K = self.n_classes_
            F = np.tile(self.base_margin_[None, :, :], (N, 1, 1))
            for round_trees in self.trees_:
                for c in range(K):
                    step = round_trees[c].predict_tree_weights(Z_scaled, self.feature_bank_)
                    F[:, c, :] += self.learning_rate * step
            return F

    def predict_opns_proba(self, X: np.ndarray) -> OPNsTensor:
        """
        Returns class probabilities in OPNs:
        - shape [N, n_classes, 2]
        """
        F = self.predict_opns_margin(X)
        N = F.shape[0]

        if self.n_classes_ == 2:
            P1 = sigmoid_opns(OPNsTensor(F)).data  # [N, 2]
            P0 = 1.0 - P1
            P = np.stack([P0, P1], axis=1)  # [N, 2, 2]
            return OPNsTensor(probabilities(P, paired=True))
        else:
            K = self.n_classes_
            max_F = np.max(F, axis=1, keepdims=True)
            exp_F = np.exp(F - max_F)
            sum_exp = np.sum(exp_F, axis=1, keepdims=True)
            P = exp_F / sum_exp  # [N, K, 2]
            return OPNsTensor(probabilities(P, paired=True))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Decodes spectral probabilities: decode_proba(P) = (P_p + P_q) / 2.0.
        Returns array [N, n_classes].
        """
        opns_proba = self.predict_opns_proba(X)
        return opns_proba.decode_proba()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Returns discrete class predictions.
        """
        proba = self.predict_proba(X)
        pred_idx = np.argmax(proba, axis=-1)
        return self.classes_[pred_idx]
