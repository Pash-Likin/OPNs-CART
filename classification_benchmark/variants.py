"""Pair-search experiments built on the archived selected30 learner."""
from collections import OrderedDict
from dataclasses import asdict, dataclass
import numpy as np

from opns_native_ensemble.encoding import FeatureBank, FeatureCandidate
from opns_native_ensemble.native_tree import NativeOPNsTree, NativeOPNsNode
from opns_native_ensemble.preprocessing import NativeOPNsPreprocessor
from opns_native_ensemble.statistics import compute_node_weight_and_class_counts, compute_gini_impurity
from opns_native_ensemble.routing import compute_split_masks
from opns_native_ensemble.split_exact import safe_threshold, SplitResultRF
from opns_native_ensemble.decision_policy import compare_split_candidates


@dataclass(frozen=True)
class Variant:
    pool: str = "capped"
    budget: str = "original"
    engine: str = "reference"
    guided: bool = False


VARIANTS = {
    "original": Variant(),
    "cached_exact": Variant(engine="cached"),
    "fast_exact": Variant(engine="vectorized"),
    "light": Variant(budget="light"),
    "matching2": Variant(pool="matching2"),
    "matching2_light": Variant(pool="matching2", budget="light"),
    "depth_light": Variant(budget="depth"),
    "pair_cap4": Variant(budget="cap4"),
    "guided_light": Variant(budget="light", guided=True),
}


def vectorized_threshold(channel_vals, channel_active_mask, effective_weights, y,
                         n_classes, parent_weight, parent_impurity, root_weight,
                         min_leaf_weight=1.0, audit=None):
    """Batch Gini arithmetic, retaining the archived sequential tolerance rule."""
    indices = np.flatnonzero(channel_active_mask > 0)
    if len(indices) < 2:
        return None
    order = np.argsort(channel_vals[indices])
    indices = indices[order]
    values = channel_vals[indices]
    weights = effective_weights[indices]
    labels = y[indices]
    total = np.sum(weights)
    if total < 2 * min_leaf_weight:
        return None
    totals = np.bincount(labels, weights=weights, minlength=n_classes)
    increments = np.zeros((len(indices), n_classes), dtype=np.float64)
    increments[np.arange(len(indices)), labels] = weights
    counts = np.cumsum(increments, axis=0)[:-1]
    left = np.cumsum(weights)[:-1]
    right = total - left
    distinct = values[:-1] != values[1:]
    if audit is not None:
        audit["threshold_evaluations"] += int(np.count_nonzero(distinct))
    legal = distinct & (left >= min_leaf_weight) & (right >= min_leaf_weight)
    positions = np.flatnonzero(legal)
    if not len(positions):
        return None
    left_probs = counts[positions] / left[positions, None]
    right_probs = (totals - counts[positions]) / right[positions, None]
    left_gini = np.maximum(0.0, 1.0 - np.sum(left_probs ** 2, axis=1))
    right_gini = np.maximum(0.0, 1.0 - np.sum(right_probs ** 2, axis=1))
    gains = (parent_weight * parent_impurity - left[positions] * left_gini
             - right[positions] * right_gini) / max(root_weight, 1e-12)
    best_gain = -np.inf
    best_position = None
    for position, gain in zip(positions, gains):
        if gain > best_gain + 1e-12:
            best_gain = float(gain)
            best_position = int(position)
    theta = safe_threshold(float(values[best_position]), float(values[best_position + 1]))
    return theta, best_gain, float(left[best_position]), float(right[best_position])


def fast_split(candidates, Z_scaled, M_node, effective_weights, y, n_classes,
               W_parent, I_parent, W_root, min_leaf_weight, audit, *, single_channel=False, rank_channel=None):
    best = None
    best_rank = None
    for candidate in candidates:
        values = candidate.compute(Z_scaled)
        results = []
        for channel in range(1 if single_channel else 2):
            result = vectorized_threshold(
                values[:, channel], M_node[:, channel], effective_weights, y,
                n_classes, W_parent[channel], I_parent[channel], W_root[channel],
                min_leaf_weight, audit)
            if result is None:
                break
            results.append(result)
        if single_channel and results:
            results.append(results[0])
        if len(results) != 2:
            continue
        score = (results[0][1] + results[1][1]) / 2.0
        if score <= 0:
            continue
        proposal = SplitResultRF(candidate.candidate_id, results[0][0], results[1][0],
                                 results[0][1], results[1][1], score)
        rank = score if rank_channel is None else results[rank_channel][1]
        if best is None or compare_split_candidates(
                rank, proposal.candidate_id, proposal.theta_p, proposal.theta_q,
                best_rank, best.candidate_id, best.theta_p, best.theta_q):
            best, best_rank = proposal, rank
    return best


class CachedCandidate:
    def __init__(self, candidate, bank):
        self.candidate_id = candidate.candidate_id
        self.kind = candidate.kind
        self.feature_indices = candidate.feature_indices
        self.name = candidate.name
        self.original = candidate
        self.bank = bank

    def compute(self, values):
        if values is not self.bank.training_values:
            return self.original.compute(values)
        cache = self.bank.cache
        if self.candidate_id in cache:
            result = cache.pop(self.candidate_id)
            cache[self.candidate_id] = result
            self.bank.cache_hits += 1
            return result
        result = self.original.compute(values)
        self.bank.cache_misses += 1
        if result.nbytes <= self.bank.cache_limit:
            while cache and self.bank.cache_bytes + result.nbytes > self.bank.cache_limit:
                _, removed = cache.popitem(last=False)
                self.bank.cache_bytes -= removed.nbytes
            cache[self.candidate_id] = result
            self.bank.cache_bytes += result.nbytes
            self.bank.peak_cache_bytes = max(self.bank.peak_cache_bytes, self.bank.cache_bytes)
        return result


class TrialBank(FeatureBank):
    def __init__(self, d, seed, spec, training_values, cache_mb):
        self.spec = spec
        self.training_values = training_values
        self.cache = OrderedDict()
        self.cache_bytes = self.peak_cache_bytes = self.cache_hits = self.cache_misses = 0
        self.cache_limit = int(cache_mb * 1024 ** 2)
        super().__init__(d, seed=seed)
        if spec.engine in ("cached", "vectorized"):
            self.candidates = [CachedCandidate(candidate, self) for candidate in self.candidates]

    def _build_bank(self):
        if self.spec.pool == "capped":
            super()._build_bank()
            return
        self.candidates = [FeatureCandidate(j, "axis", (j,), f"axis_{j}")
                           for j in range(self.n_features)]
        rng = np.random.default_rng(self.seed)
        pairs = set()
        for _ in range(2):
            order = rng.permutation(self.n_features)
            for index in range(0, self.n_features - 1, 2):
                pairs.add(tuple(sorted((int(order[index]), int(order[index + 1])))))
        for a, b in sorted(pairs):
            self.candidates.append(FeatureCandidate(len(self.candidates), "pair", (a, b), f"pair_{a}_{b}"))


def coarse_scores(bank, values, y, bins=16):
    """Fold-local root proxy, with zero mass on constant/illegal projections."""
    classes = int(np.max(y)) + 1
    totals = np.bincount(y, minlength=classes)
    parent = 1.0 - np.sum((totals / len(y)) ** 2)
    scores = {}
    for candidate in bank.candidates:
        if candidate.kind != "pair":
            continue
        projected = candidate.compute(values)
        gains = []
        for channel in (0, 1):
            cuts = np.unique(np.quantile(projected[:, channel], np.linspace(0, 1, bins + 1)[1:-1]))
            best = 0.0
            for cut in cuts:
                left_mask = projected[:, channel] <= cut
                count = int(np.sum(left_mask))
                if count == 0 or count == len(y):
                    continue
                left = np.bincount(y[left_mask], minlength=classes)
                right = totals - left
                gain = parent - count / len(y) * (1 - np.sum((left / count) ** 2))
                gain -= (len(y) - count) / len(y) * (1 - np.sum((right / (len(y) - count)) ** 2))
                best = max(best, float(gain))
            gains.append(best)
        scores[candidate.candidate_id] = sum(gains) / 2
    return scores


class TrialTree(NativeOPNsTree):
    def __init__(self, spec, pair_scores=None, **kwargs):
        super().__init__(**kwargs)
        self.spec = spec
        self.pair_scores = pair_scores or {}
        self.current_depth = 0
        self.boundary_counts_ = {"one_channel_below_split_support": 0,
                                 "split_with_one_zero_gain_channel": 0}

    def _sample_node_candidates(self, bank, rng):
        coefficient = self.c_param
        if self.spec.budget == "light" or (self.spec.budget == "depth" and self.current_depth >= 2):
            self.c_param = 1
        try:
            selected = super()._sample_node_candidates(bank, rng)
        finally:
            self.c_param = coefficient
        if self.spec.budget == "cap4":
            axes = [candidate for candidate in selected if candidate.kind == "axis"]
            pairs = [candidate for candidate in selected if candidate.kind == "pair"]
            selected = axes + pairs[:4]
        if self.spec.guided:
            axes = [candidate for candidate in selected if candidate.kind == "axis"]
            pair_count = sum(candidate.kind == "pair" for candidate in selected)
            pairs = [candidate for candidate in bank.candidates if candidate.kind == "pair"]
            if pair_count:
                scores = np.array([self.pair_scores[c.candidate_id] for c in pairs])
                probabilities = np.full(len(pairs), 1.0 / len(pairs))
                if scores.sum() > 0:
                    probabilities = 0.25 * probabilities + 0.75 * scores / scores.sum()
                indices = rng.choice(len(pairs), pair_count, replace=False, p=probabilities)
                selected = axes + [pairs[index] for index in indices]
        self.candidate_log_[-1] = [candidate.candidate_id for candidate in selected]
        return selected

    def _select_split(self, *args):
        return fast_split(*args)

    def _build_rf_node(self, Z_scaled, y, effective_weights, feature_bank,
                       M_node, W_root, depth, rng):
        # The reference engine delegates the entire node routine to the archived class.
        self.current_depth = depth
        if self.spec.engine != "vectorized":
            return super()._build_rf_node(Z_scaled, y, effective_weights, feature_bank,
                                          M_node, W_root, depth, rng)
        node_id = self.node_counter_
        self.node_counter_ += 1
        weights, counts = compute_node_weight_and_class_counts(M_node, effective_weights, y, self.n_classes_)
        probabilities, impurities = compute_gini_impurity(weights, counts)
        can_split = (impurities > 0) & (weights >= 2 * self.min_samples_leaf)
        below_support = weights < 2 * self.min_samples_leaf
        if (impurities == 0).all() or (self.max_depth is not None and depth >= self.max_depth):
            return NativeOPNsNode(node_id, depth, True, leaf_probs=probabilities)
        if below_support.any():
            self.boundary_counts_["one_channel_below_split_support"] += int(can_split.any())
            return NativeOPNsNode(node_id, depth, True, leaf_probs=probabilities)
        candidates = self._sample_node_candidates(feature_bank, rng)
        split = self._select_split(candidates, Z_scaled, M_node, effective_weights, y,
                           self.n_classes_, weights, impurities, W_root,
                           self.min_samples_leaf, self.search_counters_)
        if split is None:
            return NativeOPNsNode(node_id, depth, True, leaf_probs=probabilities)
        if (split.delta_p == 0 and split.delta_q > 0) or (split.delta_q == 0 and split.delta_p > 0):
            self.boundary_counts_["split_with_one_zero_gain_channel"] += 1
        projected = feature_bank.get_candidate(split.candidate_id).compute(Z_scaled)
        left, right = compute_split_masks(M_node, projected, split.theta_p, split.theta_q,
                                          default_p=split.default_p, default_q=split.default_q)
        node = NativeOPNsNode(node_id, depth, False, split.candidate_id, split.theta_p, split.theta_q,
                              default_p=split.default_p, default_q=split.default_q)
        node.left_child = self._build_rf_node(Z_scaled, y, effective_weights, feature_bank,
                                              left, W_root, depth + 1, rng)
        node.right_child = self._build_rf_node(Z_scaled, y, effective_weights, feature_bank,
                                               right, W_root, depth + 1, rng)
        return node


class TrialModel:
    bank_type = TrialBank
    tree_type = TrialTree

    def __init__(self, variant, seed=42, cache_mb=64, **parameters):
        self.variant = variant
        self.spec = VARIANTS[variant]
        self.seed = seed
        self.cache_mb = cache_mb
        self.parameters = parameters

    def fit(self, X, y):
        self.classes_, labels = np.unique(y, return_inverse=True)
        self.preprocessor = NativeOPNsPreprocessor()
        values, _ = self.preprocessor.fit_transform(X)
        self.bank = self.bank_type(X.shape[1], self.seed, self.spec, values, self.cache_mb)
        scores = coarse_scores(self.bank, values, labels) if self.spec.guided else None
        self.tree = self.tree_type(self.spec, scores, tree_method="exact", **self.parameters)
        self.tree.fit_rf(values, labels, np.ones(len(y)), self.bank, np.random.default_rng(self.seed))
        self.bank.training_values = None
        self.bank.cache.clear()
        self.bank.cache_bytes = 0
        return self

    def predict_channels(self, X):
        values, _ = self.preprocessor.transform(X)
        return self.tree.predict_tree_proba(values, self.bank)

    def json(self):
        def node_data(node):
            if node.is_leaf:
                return {"leaf": True, "p": node.leaf_probs.tolist(), "depth": node.depth}
            return {"leaf": False, "candidate": node.candidate_id, "theta_p": node.theta_p,
                    "theta_q": node.theta_q, "depth": node.depth,
                    "left": node_data(node.left_child), "right": node_data(node.right_child)}
        return {"schema": "pairing_trials_v1", "variant": self.variant, "spec": asdict(self.spec),
                "classes": self.classes_.tolist(), "seed": self.seed, "parameters": self.parameters,
                "medians": self.preprocessor.medians_.tolist(), "means": self.preprocessor.means_.tolist(),
                "stds": self.preprocessor.stds_.tolist(), "root": node_data(self.tree.root),
                "bank": [{"id": c.candidate_id, "kind": c.kind, "indices": list(c.feature_indices)}
                         for c in getattr(self.bank, "output_candidates", self.bank.candidates)],
                "pool_pair_indices": [list(c.feature_indices) for c in self.bank.candidates if c.kind == "pair"],
                "candidate_log": self.tree.candidate_log_,
                "search_counters": self.tree.search_counters_, "cache_hits": self.bank.cache_hits,
                "cache_misses": self.bank.cache_misses, "peak_cache_bytes": self.bank.peak_cache_bytes}


def replay(data, X, *, measure_regions=False):
    values = np.asarray(X, dtype=float).copy()
    for index, median in enumerate(data["medians"]):
        values[np.isnan(values[:, index]), index] = median
    values = (values - np.array(data["means"])) / np.array(data["stds"])
    if data.get("schema") == "pairing_trials_v2_cart":
        # sklearn rounds inputs to float32 and compares them against double thresholds.
        values = values.astype(np.float32).astype(np.float64)
    output = np.zeros((len(values), len(data["classes"]), 2))
    leaf_pairs = set()
    for index, row in enumerate(values):
        leaves = []
        for channel in (0, 1):
            node = data["roots"][channel] if "roots" in data else data["root"]
            while not node["leaf"]:
                candidate = data["bank"][node["candidate"]]
                indices = candidate["indices"]
                if candidate["kind"] == "axis":
                    value = row[indices[0]]
                elif candidate["kind"] == "projected_p" or (candidate["kind"] == "pair" and channel == 0):
                    value = -(row[indices[0]] + row[indices[1]])
                else:
                    value = row[indices[0]] - row[indices[1]]
                node = node["left"] if value <= node["theta_p" if channel == 0 else "theta_q"] else node["right"]
            output[index, :, channel] = np.array(node["p"])[:, channel]
            if measure_regions:
                leaves.append(id(node))
        if measure_regions:
            leaf_pairs.add(tuple(leaves))
    return (output, len(leaf_pairs)) if measure_regions else output
