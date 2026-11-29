"""
OPNs Fold-Local Preprocessing
Per Section 13 of spec/algebra_contract.md and OPNs_Ensemble_Native_Full_Goal_Plan_v2.md.
Learns statistics strictly on training fold, embeds real numbers into spectral diagonal.
"""

from typing import Optional, Tuple
import numpy as np
from .algebra.base import OPNsTensor


class NativeOPNsPreprocessor:
    """
    Fits median imputation and standard scaling fold-locally,
    then lifts features onto the OPNs spectral diagonal.
    """

    def __init__(self, with_mean: bool = True, with_std: bool = True, preserve_missing: bool = False) -> None:
        self.with_mean = with_mean
        self.with_std = with_std
        self.preserve_missing = preserve_missing
        self.medians_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.stds_: Optional[np.ndarray] = None
        self.n_features_in_: int = 0

    def fit(self, X: np.ndarray) -> "NativeOPNsPreprocessor":
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"X must be 2-dimensional, got shape {arr.shape}")
        if len(arr) == 0 or arr.shape[1] == 0 or np.any(np.isinf(arr)):
            raise ValueError("training X must be nonempty with no infinity")

        self.n_features_in_ = arr.shape[1]
        self.medians_ = self.means_ = self.stds_ = None

        # Fold-local median calculation ignoring NaNs
        try:
            with np.errstate(over='raise', invalid='raise'):
                self.medians_ = np.nanmedian(arr, axis=0)
        except FloatingPointError as error:
            raise ValueError('finite input exceeds float64 median capacity') from error
        # Handle all-NaN column fallback
        nan_cols = np.isnan(self.medians_)
        if np.any(nan_cols):
            self.medians_[nan_cols] = 0.0

        # Replace NaNs with medians to compute mean and std
        imputed = arr.copy()
        for j in range(self.n_features_in_):
            mask = np.isnan(imputed[:, j])
            if np.any(mask):
                imputed[mask, j] = self.medians_[j]

        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                self.means_ = np.mean(imputed, axis=0) if self.with_mean else np.zeros(self.n_features_in_)
                stds = np.std(imputed, axis=0) if self.with_std else np.ones(self.n_features_in_)
                stds[stds < 1e-12] = 1.0
                self.stds_ = stds
        except FloatingPointError as error:
            raise ValueError('finite input exceeds float64 preprocessing statistical capacity') from error
        self._validate_statistics()

        return self

    def _validate_statistics(self):
        if not all(np.all(np.isfinite(value)) for value in (self.medians_, self.means_, self.stds_)) or np.any(self.stds_ <= 0):
            raise ValueError('preprocessing statistics must be finite with strictly positive scales')

    def transform(self, X: np.ndarray) -> Tuple[np.ndarray, OPNsTensor]:
        """
        Transforms real tabular data into:
        1. Scaled numpy array [N, d]
        2. Diagonal OPNsTensor [N, d, 2]
        """
        if self.medians_ is None or self.means_ is None or self.stds_ is None:
            raise RuntimeError("Preprocessor must be fitted before transforming.")
        self._validate_statistics()

        arr = np.asarray(X, dtype=np.float64).copy()
        if arr.ndim != 2 or np.any(np.isinf(arr)):
            raise ValueError("X must be a matrix with no infinity")
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Feature dimension mismatch: expected {self.n_features_in_}, got {arr.shape[1]}"
            )

        # Impute
        if not self.preserve_missing:
            for j in range(self.n_features_in_):
                mask = np.isnan(arr[:, j])
                if np.any(mask):
                    arr[mask, j] = self.medians_[j]

        # Scale
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                scaled = (arr - self.means_) / self.stds_
        except FloatingPointError as error:
            raise ValueError('finite input exceeds float64 preprocessing transform capacity') from error
        if np.any(np.isinf(scaled)) or np.any(np.isnan(scaled) & ~np.isnan(arr)):
            raise ValueError('preprocessing generated a nonfinite value from finite input')

        # Lift onto spectral diagonal iota(z)
        lifted = OPNsTensor.lift_real(scaled)
        return scaled, lifted

    def fit_transform(self, X: np.ndarray) -> Tuple[np.ndarray, OPNsTensor]:
        return self.fit(X).transform(X)
