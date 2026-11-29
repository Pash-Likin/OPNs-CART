"""
Comparison Baselines, Ablations, and Equivalents
Per Section 12.1 of OPNs_Ensemble_Native_Full_Goal_Plan_v2.md.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from .native_forest import NativeOPNsRandomForestClassifier
from .native_boost import NativeOPNsGBDTClassifier
from .preprocessing import NativeOPNsPreprocessor
from .encoding import FeatureBank


def generate_channel_views(Z: np.ndarray, feature_bank: FeatureBank):
    values = [candidate.compute(Z) for candidate in feature_bank.candidates]
    return np.column_stack([v[:, 0] for v in values]), np.column_stack([v[:, 1] for v in values])


class FoldRepresentation:
    """Fold-local scaling and a fixed fitted bank shared by matched F and D controls."""
    def _fit_representation(self, X):
        self.preprocessor_ = NativeOPNsPreprocessor()
        Z, _ = self.preprocessor_.fit_transform(X)
        self.feature_bank_ = FeatureBank(Z.shape[1], seed=self.random_state)
        return Z

    def _transform_representation(self, X):
        return self.preprocessor_.transform(X)[0]


def generate_feature_enhanced_data(X: np.ndarray, feature_bank: FeatureBank) -> np.ndarray:
    """
    F-RF / F-XGB: offline representation enhancement.
    Generates all axis and paired feature values and concatenates them as a standard real matrix.
    """
    cols = []
    for cand in feature_bank.candidates:
        spectral_vals = cand.compute(X)  # [N, 2]
        if cand.kind == "axis":
            cols.append(spectral_vals[:, 0:1])  # z_j
        elif cand.kind == "pair":
            cols.append(spectral_vals)  # [-(z_j + z_k), z_j - z_k]
    return np.hstack(cols)


class IndependentDualRF(FoldRepresentation):
    """
    D-RF: Trains two independent standard RF models on channel p features and channel q features,
    then averages decoded probabilities at boundary.
    """

    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = None, random_state: Optional[int] = None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.model_p = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state, n_jobs=1)
        self.model_q = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state, n_jobs=1)
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "IndependentDualRF":
        self.classes_ = np.unique(y)
        Z = self._fit_representation(X)
        self.training_views_ = generate_channel_views(Z, self.feature_bank_)
        self.model_p.fit(self.training_views_[0], y)
        self.model_q.fit(self.training_views_[1], y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        view_p, view_q = generate_channel_views(self._transform_representation(X), self.feature_bank_)
        p_p = self.model_p.predict_proba(view_p)
        p_q = self.model_q.predict_proba(view_q)
        return 0.5 * (p_p + p_q)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=-1)]


class IndependentDualGBDT(FoldRepresentation):
    """
    D-GB: Trains two independent XGBoost models and averages decoded probabilities.
    """

    def __init__(self, n_estimators: int = 100, max_depth: int = 3, learning_rate: float = 0.1, random_state: Optional[int] = None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.model_p = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=1,
        )
        self.model_q = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=1,
        )
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "IndependentDualGBDT":
        self.classes_ = np.unique(y)
        Z = self._fit_representation(X)
        self.training_views_ = generate_channel_views(Z, self.feature_bank_)
        self.model_p.fit(self.training_views_[0], y)
        self.model_q.fit(self.training_views_[1], y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        view_p, view_q = generate_channel_views(self._transform_representation(X), self.feature_bank_)
        p_p = self.model_p.predict_proba(view_p)
        p_q = self.model_q.predict_proba(view_q)
        return 0.5 * (p_p + p_q)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=-1)]


class MatchedFeatureModel(FoldRepresentation):
    def __init__(self, kind="rf", n_estimators=25, max_depth=5, learning_rate=.1, random_state=42, min_samples_leaf=1):
        self.kind=kind
        self.random_state=random_state
        if kind == "rf":
            self.model_=RandomForestClassifier(n_estimators=n_estimators,max_depth=max_depth,min_samples_leaf=min_samples_leaf,random_state=random_state,n_jobs=1)
        elif kind == "gb":
            self.model_=XGBClassifier(n_estimators=n_estimators,max_depth=max_depth,learning_rate=learning_rate,random_state=random_state,n_jobs=1,eval_metric="logloss")
        else:
            raise ValueError("kind must be rf or gb")

    def fit(self,X,y):
        Z=self._fit_representation(X)
        self.model_.fit(generate_feature_enhanced_data(Z,self.feature_bank_),y)
        self.classes_=self.model_.classes_
        return self

    def predict_proba(self,X):
        Z=self._transform_representation(X)
        return self.model_.predict_proba(generate_feature_enhanced_data(Z,self.feature_bank_))

    def predict(self,X):
        return self.classes_[np.argmax(self.predict_proba(X),axis=1)]
