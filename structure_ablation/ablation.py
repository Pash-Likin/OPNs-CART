"""Structural controls using the v4 fast_exact growth and prediction engine."""
from dataclasses import dataclass

import numpy as np

from opns_native_ensemble.decision_policy import compare_split_candidates
from opns_native_ensemble.encoding import FeatureCandidate
from opns_native_ensemble.split_exact import SplitResultRF
from v4_source import TrialBank, TrialModel, TrialTree, fast_split


class AxisBank(TrialBank):
    def _build_bank(self):
        self.candidates = [
            FeatureCandidate(index, "axis", (index,), f"axis_{index}")
            for index in range(self.n_features)
        ]


class AxisTree(TrialTree):
    def _select_split(self, *args):
        return fast_split(*args, single_channel=True)


class AxisModel(TrialModel):
    bank_type = AxisBank
    tree_type = AxisTree


def channel_prefix(values, mask, weights, labels, class_count):
    indices = np.flatnonzero(mask > 0)
    order = indices[np.argsort(values[indices])]
    increments = np.zeros((len(order) + 1, class_count), dtype=np.float64)
    increments[np.arange(1, len(order) + 1), labels[order]] = weights[order]
    return values[order], np.cumsum(increments, axis=0)


def shared_threshold_split(candidates, values, masks, weights, labels, class_count,
                           parent_weights, impurities, root_weights, min_leaf, counters):
    best = None
    for candidate in candidates:
        projected = candidate.compute(values)
        channels = [
            channel_prefix(projected[:, ch], masks[:, ch], weights, labels, class_count)
            for ch in (0, 1)
        ]
        bounds = np.union1d(channels[0][0], channels[1][0])
        lo, hi = bounds[:-1], bounds[1:]
        midpoint = lo / 2 + hi / 2
        thresholds = np.where((lo <= midpoint) & (midpoint < hi), midpoint, lo)
        counters["threshold_evaluations"] += len(thresholds)
        legal = np.ones(len(thresholds), dtype=bool)
        gains = []
        for ch, (ordered, prefix) in enumerate(channels):
            cut = np.searchsorted(ordered, thresholds, side="right")
            left = prefix[cut]
            right = prefix[-1] - left
            left_mass = left.sum(axis=1)
            right_mass = right.sum(axis=1)
            legal &= (left_mass >= min_leaf) & (right_mass >= min_leaf)
            left_prob = left / np.maximum(left_mass, 1e-12)[:, None]
            right_prob = right / np.maximum(right_mass, 1e-12)[:, None]
            left_gini = np.maximum(0.0, 1 - np.sum(left_prob ** 2, axis=1))
            right_gini = np.maximum(0.0, 1 - np.sum(right_prob ** 2, axis=1))
            gain = parent_weights[ch] * impurities[ch] - left_mass * left_gini - right_mass * right_gini
            gains.append(gain / max(root_weights[ch], 1e-12))
        average = (gains[0] + gains[1]) / 2
        score = -np.inf
        position = None
        for i in np.flatnonzero(legal):
            if average[i] > score + 1e-12:
                score, position = float(average[i]), i
        if position is None or score <= 0:
            continue
        theta = float(thresholds[position])
        proposal = SplitResultRF(candidate.candidate_id, theta, theta,
                                 float(gains[0][position]), float(gains[1][position]), score)
        if best is None or compare_split_candidates(
            score, proposal.candidate_id, theta, theta,
            best.balance_gain, best.candidate_id, best.theta_p, best.theta_q,
        ):
            best = proposal
    return best


class SharedThresholdTree(TrialTree):
    def _select_split(self, *args):
        return shared_threshold_split(*args)


class SharedThresholdModel(TrialModel):
    tree_type = SharedThresholdTree


@dataclass(frozen=True)
class ScalarProjection:
    source: object
    channel: int
    candidate_id: int

    @property
    def feature_indices(self):
        return self.source.feature_indices

    @property
    def kind(self):
        return ("projected_p", "projected_q")[self.channel]

    def compute(self, values):
        projected = self.source.compute(values)[:, self.channel]
        return np.broadcast_to(projected[:, None], (len(values), 2))


class ExpandedBank(TrialBank):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.groups = {}
        self.output_candidates = []
        for candidate in self.candidates:
            if candidate.kind == "axis":
                group = (candidate,)
            else:
                first_id = len(self.output_candidates)
                group = tuple(ScalarProjection(candidate, ch, first_id + ch) for ch in (0, 1))
            self.groups[candidate.candidate_id] = group
            self.output_candidates.extend(group)

    def get_candidate(self, candidate_id):
        return self.output_candidates[candidate_id]


class ExpandedTree(TrialTree):
    def _sample_node_candidates(self, bank, rng):
        sampled = super()._sample_node_candidates(bank, rng)
        expanded = [scalar for candidate in sampled for scalar in bank.groups[candidate.candidate_id]]
        self.candidate_log_[-1] = [candidate.candidate_id for candidate in expanded]
        return expanded

    def _select_split(self, *args):
        # Each scalar appears identically in both channels. One scan suffices.
        return fast_split(*args, single_channel=True)


class ExpandedModel(TrialModel):
    bank_type = ExpandedBank
    tree_type = ExpandedTree


MODEL_TYPES = {
    "fast_exact": TrialModel,
    "axis_only": AxisModel,
    "shared_threshold": SharedThresholdModel,
    "expanded_real_cart": ExpandedModel,
}
DECODE_CONTROLS = ("decode_p", "decode_q")
