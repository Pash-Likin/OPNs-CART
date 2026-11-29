"""Explicit scalar API boundaries; these checks never repair invalid predictions."""
import numpy as np


def sample_weights(weights, n, require_positive=True):
    result = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).copy()
    if result.shape != (n,) or not np.all(np.isfinite(result)) or np.any(result < 0):
        raise ValueError("sample_weight must be a finite nonnegative vector matching X rows")
    total = np.sum(result)
    if not np.isfinite(total) or (require_positive and total <= 0):
        raise ValueError("sample_weight must have finite positive total mass")
    return result


def training_arrays(X, y):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a nonempty matrix")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError("y must be a vector matching X rows")
    if np.any(np.isinf(X)):
        raise ValueError("X may contain NaN, but not infinity")
    if np.issubdtype(y.dtype, np.number) and not np.all(np.isfinite(y)):
        raise ValueError("labels must be finite")
    return X, y


def probabilities(P, paired=False):
    input_dtype = np.asarray(P).dtype
    tolerance = max(1e-10, 8 * np.finfo(input_dtype).eps) if np.issubdtype(input_dtype, np.floating) else 1e-10
    P = np.asarray(P, dtype=np.float64)
    expected_ndim = 3 if paired else 2
    if P.ndim != expected_ndim or P.shape[1] < 2 or (paired and P.shape[-1] != 2):
        raise ValueError("invalid probability shape")
    if not np.all(np.isfinite(P)) or np.any(P < 0) or np.any(P > 1):
        raise ValueError("probabilities must be finite and in [0,1]")
    if not np.allclose(P.sum(axis=1), 1.0, rtol=tolerance, atol=1e-12):
        raise ValueError("probabilities must sum to one on the class axis")
    return P


def tree_parameters(n_estimators, max_depth, min_leaf, c, rho):
    if n_estimators < 1 or int(n_estimators) != n_estimators:
        raise ValueError("n_estimators must be a positive integer")
    if max_depth is not None and (max_depth < 0 or int(max_depth) != max_depth):
        raise ValueError("max_depth must be a nonnegative integer or None")
    if not np.isfinite(min_leaf) or min_leaf <= 0:
        raise ValueError("minimum child mass must be positive and finite")
    if c < 1 or int(c) != c or not np.isfinite(rho) or not 0 <= rho <= 1:
        raise ValueError("c must be a positive integer and rho must be in [0,1]")
