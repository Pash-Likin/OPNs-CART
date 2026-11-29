"""Fast-exact treatments for candidate budgets and split ranking."""
from itertools import combinations
from math import ceil, floor, sqrt

import numpy as np

from opns_native_ensemble.encoding import FeatureCandidate
from v4_source import TrialBank, TrialModel, TrialTree, fast_split

REFERENCE = "fast_exact"
POOL_SWEEP = ("pool_half", REFERENCE, "pool_all")
SLOT_SWEEP = ("slots_low", REFERENCE, "slots_high")
RANK_SWEEP = (REFERENCE, "rank_p", "rank_q")
METHODS = tuple(dict.fromkeys((*POOL_SWEEP, *SLOT_SWEEP, *RANK_SWEEP)))


def pair_limit(dimension):
    return min(dimension * (dimension - 1) // 2, 2 * dimension, 256)


def node_quotas(dimension, pair_count, coefficient, rho):
    """Compute the axis and pair quotas of the archived v4 sampler."""
    slots = min(dimension + pair_count, max(2, ceil(coefficient * sqrt(dimension))))
    pair_slots = min(pair_count, slots - 1, max(1, floor(rho * slots))) if pair_count and rho > 0 else 0
    return min(dimension, slots - pair_slots), pair_slots


def half_limit(dimension):
    count = pair_limit(dimension)
    _, pair_slots = node_quotas(dimension, count, 2, 0.5)
    # Both quotas must remain attainable even for very narrow data.
    requested_slots = min(dimension + count, max(2, ceil(2 * sqrt(dimension))))
    return max(ceil(count / 2), pair_slots, requested_slots - dimension)


class PoolBank(TrialBank):
    """Keep the v4 pool order for common pairs and change only its coverage."""
    def _build_bank(self):
        super()._build_bank()
        dimension = self.n_features
        axes = self.candidates[:dimension]
        original = [candidate.feature_indices for candidate in self.candidates[dimension:]]
        pairs = self.revised_pairs(original)
        self.candidates = axes + [
            FeatureCandidate(dimension + index, "pair", (a, b), f"pair_{a}_{b}")
            for index, (a, b) in enumerate(pairs)
        ]


class HalfBank(PoolBank):
    def revised_pairs(self, original):
        count = half_limit(self.n_features)
        if count == len(original):
            return original
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 2718]))
        indices = np.sort(rng.choice(len(original), size=count, replace=False))
        return [original[index] for index in indices]


class AllBank(PoolBank):
    def revised_pairs(self, original):
        included = set(original)
        return original + [
            pair for pair in combinations(range(self.n_features), 2) if pair not in included
        ]


class HalfPoolModel(TrialModel):
    bank_type = HalfBank


class AllPoolModel(TrialModel):
    bank_type = AllBank


class RankPTree(TrialTree):
    def _select_split(self, *args):
        return fast_split(*args, rank_channel=0)


class RankQTree(TrialTree):
    def _select_split(self, *args):
        return fast_split(*args, rank_channel=1)


class RankPModel(TrialModel):
    tree_type = RankPTree


class RankQModel(TrialModel):
    tree_type = RankQTree


def fit_settings(method, dimension, binding, cache_mb):
    parameters = binding["parameters"].copy()
    if parameters["c_param"] != 2 or parameters["rho_param"] != 0.5:
        raise ValueError("The sensitivity protocol expects the frozen v4 c=2 and rho=0.5")
    c_settings = {"slots_low": 1, "slots_high": 3}
    constructors = {
        "pool_half": HalfPoolModel, "pool_all": AllPoolModel,
        "rank_p": RankPModel, "rank_q": RankQModel,
    }
    parameters["c_param"] = c_settings.get(method, 2)
    constructor = constructors.get(method, TrialModel)
    model = constructor("fast_exact", seed=binding["seed"], cache_mb=cache_mb, **parameters)
    pair_counts = {"pool_half": half_limit(dimension), "pool_all": dimension * (dimension - 1) // 2}
    pair_count = pair_counts.get(method, pair_limit(dimension))
    axis_slots, pair_slots = node_quotas(dimension, pair_count, parameters["c_param"], parameters["rho_param"])
    if method in POOL_SWEEP and (axis_slots, pair_slots) != node_quotas(dimension, pair_limit(dimension), 2, 0.5):
        raise RuntimeError("Pair pool experiment changed the node quotas")
    return model, {"pool_pairs": pair_count, "axis_slots": axis_slots, "pair_slots": pair_slots,
                   "c_param": parameters["c_param"]}
