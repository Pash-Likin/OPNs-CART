"""
OPNs Feature Pair Encoding and Candidate Bank
Per Section 5.1 of spec/routing_contract.md.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from .algebra.base import OPNsTensor


@dataclass(frozen=True)
class FeatureCandidate:
    candidate_id: int
    kind: str  # "axis" or "pair"
    feature_indices: Tuple[int, ...]  # (j,) or (j, k)
    name: str

    def compute(self, Z: np.ndarray) -> np.ndarray:
        """
        Given scaled numeric array Z of shape [N, d],
        returns spectral coordinates array [N, 2] for this candidate.
        """
        if self.kind == "axis":
            j = self.feature_indices[0]
            col = Z[:, j]
            # S(D_j) = (z_j, z_j)
            return np.stack([col, col], axis=-1)
        elif self.kind == "pair":
            j, k = self.feature_indices
            col_j = Z[:, j]
            col_k = Z[:, k]
            # S(A_jk) = (-(z_j + z_k), z_j - z_k)
            p = -(col_j + col_k)
            q = col_j - col_k
            return np.stack([p, q], axis=-1)
        else:
            raise ValueError(f"Unknown candidate kind: {self.kind}")


class FeatureBank:
    """
    Builds and manages axis candidates and paired idempotent feature candidates.
    """

    def __init__(
        self,
        n_features: int,
        pair_pool_rule: str = "min_2d_256_all_legal_pairs",
        seed: Optional[int] = None,
    ) -> None:
        self.n_features = n_features
        if not isinstance(n_features, (int, np.integer)) or n_features < 1:
            raise ValueError("n_features must be a positive integer")
        if pair_pool_rule != "min_2d_256_all_legal_pairs":
            raise ValueError(f"unsupported pair pool rule: {pair_pool_rule}")
        self.pair_pool_rule = pair_pool_rule
        self.seed = seed
        self.candidates: List[FeatureCandidate] = []
        self._build_bank()

    def _build_bank(self) -> None:
        # 1. Single axis features: D_j = iota(z_j)
        c_id = 0
        for j in range(self.n_features):
            self.candidates.append(
                FeatureCandidate(
                    candidate_id=c_id,
                    kind="axis",
                    feature_indices=(j,),
                    name=f"axis_{j}",
                )
            )
            c_id += 1

        # 2. Pair bank if d >= 2
        if self.n_features >= 2:
            n_pairs = self.n_features * (self.n_features - 1) // 2
            max_pairs = min(2 * self.n_features, 256, n_pairs)

            rng = np.random.default_rng(self.seed)
            if n_pairs <= max_pairs:
                indices = range(n_pairs)
            else:
                indices = rng.choice(n_pairs, size=max_pairs, replace=False)
            selected_pairs = [self._unrank_pair(int(i), self.n_features) for i in indices]

            for j, k in selected_pairs:
                self.candidates.append(
                    FeatureCandidate(
                        candidate_id=c_id,
                        kind="pair",
                        feature_indices=(j, k),
                        name=f"pair_{j}_{k}",
                    )
                )
                c_id += 1

    @staticmethod
    def _unrank_pair(rank: int, d: int) -> Tuple[int, int]:
        """Invert lexicographic combination rank in O(log d), without an O(d^2) table."""
        prefix = lambda j: j * (2 * d - j - 1) // 2
        lo, hi = 0, d - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if prefix(mid) <= rank:
                lo = mid
            else:
                hi = mid
        return lo, lo + 1 + rank - prefix(lo)

    def to_dict(self):
        return {
            "version": 1, "coordinate_kind": "spectral_pq", "dtype": "float64",
            "transform": "axis_diagonal_pair_negative_sum_difference_v1",
            "n_features": self.n_features, "pair_pool_rule": self.pair_pool_rule,
            "seed": self.seed,
            "candidates": [{"candidate_id": c.candidate_id, "kind": c.kind,
                            "feature_indices": list(c.feature_indices), "name": c.name}
                           for c in self.candidates],
        }

    @classmethod
    def from_dict(cls, data):
        if data.get("version") != 1 or data.get("coordinate_kind") != "spectral_pq" or data.get("transform") != "axis_diagonal_pair_negative_sum_difference_v1":
            raise ValueError("unsupported serialized FeatureBank contract")
        bank = cls.__new__(cls)  # restore fitted definitions; never call RNG at load
        bank.n_features = data["n_features"]
        bank.pair_pool_rule = data["pair_pool_rule"]
        bank.seed = data["seed"]
        bank.candidates = []
        seen = set()
        for index, item in enumerate(data["candidates"]):
            indices = tuple(item["feature_indices"])
            kind = item["kind"]
            if item["candidate_id"] != index or kind not in {"axis", "pair"}:
                raise ValueError("invalid candidate ID or kind")
            if len(indices) != (1 if kind == "axis" else 2) or any(i < 0 or i >= bank.n_features for i in indices):
                raise ValueError("invalid feature indices")
            if kind == "pair" and indices[0] >= indices[1]:
                raise ValueError("pair indices must be strictly increasing")
            if (kind, indices) in seen:
                raise ValueError("duplicate candidate definition")
            seen.add((kind, indices))
            bank.candidates.append(FeatureCandidate(index, kind, indices, item["name"]))
        return bank

    @property
    def total_candidates(self) -> int:
        return len(self.candidates)

    def get_candidate(self, cid: int) -> FeatureCandidate:
        return self.candidates[cid]
