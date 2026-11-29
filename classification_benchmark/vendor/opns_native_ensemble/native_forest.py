"""
Native OPNs Random Forest Classifier
Per Section 7 of OPNs_Ensemble_Native_Full_Goal_Plan_v2.md.
"""

from typing import List, Optional
import numpy as np
from .algebra.base import OPNsTensor
from .encoding import FeatureBank
from .native_tree import NativeOPNsTree
from .preprocessing import NativeOPNsPreprocessor
from .sampling import generate_bootstrap_multiplicities
from .validation import training_arrays, sample_weights, probabilities, tree_parameters


class NativeOPNsRandomForestClassifier:
    """
    End-to-End Native OPNs Random Forest Classifier.
    - Statistics, Gini impurity, node weights, and leaf values all computed in OPNs.
    - Uses paired idempotent mask routing with shared tree topology.
    - Tree probabilities aggregated natively in OPNs.
    - Standard scikit-learn compatible fit / predict / predict_proba API with explicit decode boundary.
    """
    tree_type = NativeOPNsTree

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_leaf: float = 1.0,
        c_param: int = 1,
        rho_param: float = 0.5,
        pair_pool_rule: str = "min_2d_256_all_legal_pairs",
        random_state: Optional[int] = None,
        tree_method: str = "exact",
        max_bins: int = 64,
        audit_trace: bool = False,
    ) -> None:
        tree_parameters(n_estimators, max_depth, min_samples_leaf, c_param, rho_param)
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_leaf = float(min_samples_leaf)
        self.c_param = int(c_param)
        self.rho_param = float(rho_param)
        self.pair_pool_rule = pair_pool_rule
        self.random_state = random_state
        if tree_method not in {"exact", "hist"} or max_bins < 2 or int(max_bins) != max_bins:
            raise ValueError("tree_method must be exact/hist and max_bins an integer >=2")
        self.tree_method = tree_method
        self.max_bins = int(max_bins)
        self.audit_trace = bool(audit_trace)

        self.preprocessor_: Optional[NativeOPNsPreprocessor] = None
        self.feature_bank_: Optional[FeatureBank] = None
        self.trees_: List[NativeOPNsTree] = []
        self.classes_: Optional[np.ndarray] = None
        self.n_classes_: int = 0
        self.n_features_in_: int = 0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "NativeOPNsRandomForestClassifier":
        X_arr, y_arr = training_arrays(X, y)

        # Label encoding to 0..K-1
        self.classes_, y_encoded = np.unique(y_arr, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        if self.n_classes_ < 2:
            raise ValueError("classification requires at least two training classes")
        N, self.n_features_in_ = X_arr.shape

        weights = sample_weights(sample_weight, N)

        # Fold-local preprocessing
        self.preprocessor_ = NativeOPNsPreprocessor(preserve_missing=self.tree_method == "hist")
        Z_scaled, _ = self.preprocessor_.fit_transform(X_arr)

        # Build feature bank
        self.feature_bank_ = FeatureBank(
            n_features=self.n_features_in_,
            pair_pool_rule=self.pair_pool_rule,
            seed=self.random_state,
        )

        # Initialize trees
        self.trees_ = []
        rng = np.random.default_rng(self.random_state)

        for t in range(self.n_estimators):
            tree_seed = int(rng.integers(0, 2**31 - 1))
            tree_rng = np.random.default_rng(tree_seed)

            # Generate shared bootstrap multiplicity b_i
            multiplicities, _ = generate_bootstrap_multiplicities(N, seed=tree_seed)
            effective_w = multiplicities * weights

            # Guard against all-zero effective weight
            if np.sum(effective_w) <= 0:
                effective_w = weights.copy()

            tree = self.tree_type(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                c_param=self.c_param,
                rho_param=self.rho_param,
                tree_method=self.tree_method,
                max_bins=self.max_bins,
                audit_trace=self.audit_trace,
            )
            tree.fit_rf(
                Z_scaled=Z_scaled,
                y=y_encoded,
                effective_weights=effective_w,
                feature_bank=self.feature_bank_,
                rng=tree_rng,
            )
            self.trees_.append(tree)

        return self

    def predict_opns_proba(self, X: np.ndarray) -> OPNsTensor:
        """
        Predicts aggregated class probabilities in OPNs spectral space.
        Returns OPNsTensor of shape [N, n_classes].
        """
        if self.preprocessor_ is None or self.feature_bank_ is None or not self.trees_:
            raise RuntimeError("Classifier must be fitted before predict_opns_proba.")

        X_arr = np.asarray(X, dtype=np.float64)
        Z_scaled, _ = self.preprocessor_.transform(X_arr)
        N = len(Z_scaled)

        # Sum probabilities across trees in OPNs
        P_sum = np.zeros((N, self.n_classes_, 2), dtype=np.float64)
        for tree in self.trees_:
            P_tree = tree.predict_tree_proba(Z_scaled, self.feature_bank_)
            P_sum += P_tree

        P_forest = P_sum / float(len(self.trees_))
        return OPNsTensor(probabilities(P_forest, paired=True))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Decodes spectral probabilities at the explicit boundary:
        decode_proba(P) = (P_p + P_q) / 2.0.
        Returns shape [N, n_classes].
        """
        opns_proba = self.predict_opns_proba(X)
        return opns_proba.decode_proba()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predicts discrete class labels.
        """
        proba = self.predict_proba(X)
        pred_idx = np.argmax(proba, axis=-1)
        return self.classes_[pred_idx]
