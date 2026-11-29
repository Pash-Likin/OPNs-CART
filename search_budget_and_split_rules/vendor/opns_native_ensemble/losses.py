"""
OPNs Loss Functions, Gradients, and Hessian Proxies
Per Section 8 and 9 of spec/objective_contract.md.
"""

from typing import Tuple
import numpy as np
from .algebra.base import OPNsTensor, sigmoid_opns, softplus_opns
from .validation import sample_weights


def binary_loss_and_derivatives(
    F: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes binary logistic loss, positive gradient, and exact second-order Hessian.

    Parameters:
    - F: [N, 2] margin in spectral coordinates
    - y: [N] binary target labels in {0, 1}
    - weights: [N] sample weights

    Returns:
    - loss: [N, 2] softplus(F) - Y * F
    - g: [N, 2] W * (sigmoid(F) - Y)
    - h: [N, 2] W * sigmoid(F) * (1 - sigmoid(F))
    """
    F = np.asarray(F, dtype=np.float64)
    y = np.asarray(y)
    weights = sample_weights(weights, len(F), require_positive=False)
    if F.shape != (len(y), 2) or not np.all(np.isfinite(F)) or np.any((y != 0) & (y != 1)):
        raise ValueError("binary loss expects finite [N,2] logits and binary labels")
    F_tensor = OPNsTensor(F)
    P_tensor = sigmoid_opns(F_tensor)
    P = P_tensor.data  # [N, 2]

    # Lift labels and weights
    Y = np.stack([y, y], axis=-1).astype(np.float64)
    W = np.stack([weights, weights], axis=-1).astype(np.float64)

    # Loss: W * (softplus(F) - Y * F)
    loss = W * np.logaddexp(0.0, np.where(Y == 1, -F, F))

    # Gradient: W * (P - Y)
    g = W * (P - Y)

    # Hessian: W * P * (1 - P)
    h = W * P * (1.0 - P)

    return loss, g, h


def multiclass_loss_and_derivatives(
    F: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    n_classes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes multiclass cross-entropy loss, positive gradient,
    and diagonal upper-bound Hessian proxy hbar_ic = 2 * W * P_ic * (1 - P_ic).

    Parameters:
    - F: [N, K, 2] margin tensor in spectral coordinates
    - y: [N] integer class labels
    - weights: [N] sample weights
    - n_classes: K classes

    Returns:
    - loss: [N, 2] per-sample cross-entropy
    - g: [N, K, 2] gradient per class
    - h_bar: [N, K, 2] diagonal Hessian upper-bound proxy per class
    """
    F = np.asarray(F, dtype=np.float64)
    y = np.asarray(y)
    N = F.shape[0]
    weights = sample_weights(weights, N, require_positive=False)
    if F.shape != (N, n_classes, 2) or y.shape != (N,) or not np.all(np.isfinite(F)) or not np.issubdtype(y.dtype, np.integer) or np.any(y < 0) or np.any(y >= n_classes):
        raise ValueError("multiclass loss expects finite [N,K,2] logits and training class indices")

    # Stable Softmax per sample per channel
    # Max along class axis (axis 1)
    max_F = np.max(F, axis=1, keepdims=True)  # [N, 1, 2]
    exp_F = np.exp(F - max_F)
    sum_exp = np.sum(exp_F, axis=1, keepdims=True)  # [N, 1, 2]
    P = exp_F / sum_exp  # [N, K, 2]

    # Target one-hot: [N, K, 2]
    Y_onehot = np.zeros((N, n_classes, 2), dtype=np.float64)
    for c in range(n_classes):
        mask = y == c
        Y_onehot[mask, c, :] = 1.0

    W = np.repeat(weights[:, None, None], n_classes, axis=1)  # [N, K, 1]
    W = np.repeat(W, 2, axis=2)  # [N, K, 2]

    # Gradient: W * (P - Y)
    g = W * (P - Y_onehot)

    # Hessian upper-bound proxy: 2 * W * P * (1 - P)
    h_bar = 2.0 * W * P * (1.0 - P)

    # Loss: - sum_c W_ic * Y_ic * ln(P_ic)
    # logsumexp(F)-F_y, retaining large finite penalties without clipping probability.
    loss = weights[:, None] * (np.log(sum_exp[:, 0, :]) + max_F[:, 0, :] - F[np.arange(N), y, :])

    return loss, g, h_bar
