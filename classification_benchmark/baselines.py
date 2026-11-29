"""CART comparators using fold-local preprocessing."""
from types import SimpleNamespace
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from opns_native_ensemble.encoding import FeatureCandidate
from opns_native_ensemble.native_tree import NativeOPNsNode
from opns_native_ensemble.preprocessing import NativeOPNsPreprocessor

PYTHON_BASELINES = ("cart_gini", "cart_ccp", "cart_gini_capacity", "cart_gini_pair")
ELC_PLANE_BUDGET = 2048
EXTERNAL_BASELINES = ("cart_elc", "shape2cart", "odt")
BASELINES = PYTHON_BASELINES + EXTERNAL_BASELINES


class BaselineModel:
    def __init__(self, variant, seed=42, **parameters):
        self.variant = variant
        self.seed = seed
        self.parameters = parameters

    def fit(self, X, y):
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self.preprocessor = NativeOPNsPreprocessor()
        values, _ = self.preprocessor.fit_transform(X)
        if self.variant == "cart_gini_pair":
            rng = np.random.default_rng(self.seed)
            self.estimators = []
            for _ in range(2):
                rows = rng.integers(0, len(values), size=len(values))
                seed = int(rng.integers(0, 2 ** 32))
                self.estimators.append(self._fit_cart(values[rows], encoded[rows], seed))
        else:
            self.estimators = [self._fit_cart(values, encoded, self.seed)]
        self.estimator = self.estimators[0]
        self.tree = None
        self.n_features = X.shape[1]
        return self

    def _fit_cart(self, values, labels, seed):
        return DecisionTreeClassifier(
            criterion="gini", splitter="best", random_state=seed, **self.parameters
        ).fit(values, labels)

    def _prepare_export(self):
        if self.tree is not None:
            return
        candidates = [FeatureCandidate(index, "axis", (index,), f"axis_{index}")
                      for index in range(self.n_features)]
        self.bank = SimpleNamespace(candidates=candidates, cache_hits=0, cache_misses=0,
                                    peak_cache_bytes=0)
        def convert(estimator, index, depth):
            native = estimator.tree_
            if native.children_left[index] == -1:
                probability = np.zeros(len(self.classes_))
                probability[estimator.classes_] = native.value[index, 0]
                return NativeOPNsNode(index, depth, True,
                                      leaf_probs=np.column_stack((probability, probability)))
            node = NativeOPNsNode(index, depth, False, int(native.feature[index]),
                                  float(native.threshold[index]), float(native.threshold[index]))
            node.left_child = convert(estimator, native.children_left[index], depth + 1)
            node.right_child = convert(estimator, native.children_right[index], depth + 1)
            return node

        roots = [convert(estimator, 0, 0) for estimator in self.estimators]
        self.tree = SimpleNamespace(root=roots[0], roots=roots, candidate_log_=[],
                                    search_counters_={"threshold_evaluations": None})

    def predict_channels(self, X):
        values, _ = self.preprocessor.transform(X)
        channels = []
        for estimator in self.estimators:
            probability = np.zeros((len(X), len(self.classes_)))
            probability[:, estimator.classes_] = estimator.predict_proba(values)
            channels.append(probability)
        if len(channels) == 1:
            channels.append(channels[0])
        return np.stack(channels, axis=-1)

    def json(self):
        self._prepare_export()
        def node_data(node):
            if node.is_leaf:
                return {"leaf": True, "p": node.leaf_probs.tolist(), "depth": node.depth}
            return {"leaf": False, "candidate": node.candidate_id, "theta_p": node.theta_p,
                    "theta_q": node.theta_q, "depth": node.depth,
                    "left": node_data(node.left_child), "right": node_data(node.right_child)}
        trees = ({"root": node_data(self.tree.root)} if len(self.tree.roots) == 1 else
                 {"roots": [node_data(root) for root in self.tree.roots]})
        return {"schema": "pairing_trials_v2_cart", "variant": self.variant,
                "classes": self.classes_.tolist(), "seed": self.seed, "parameters": self.parameters,
                "medians": self.preprocessor.medians_.tolist(), "means": self.preprocessor.means_.tolist(),
                "stds": self.preprocessor.stds_.tolist(), **trees,
                "bank": [{"id": c.candidate_id, "kind": c.kind, "indices": list(c.feature_indices)}
                         for c in self.bank.candidates], "candidate_log": [],
                "search_counters": self.tree.search_counters_, "cache_hits": 0,
                "cache_misses": 0, "peak_cache_bytes": 0}
