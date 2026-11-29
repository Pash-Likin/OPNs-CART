"""
OPNs Algebra Base Implementations: OPNsScalar and OPNsTensor
Adheres strictly to spec/algebra_contract.md and Zhou (2026).
"""

from __future__ import annotations
import math
from typing import Any, Optional, Sequence, Tuple, Union
import numpy as np


def _phi(x: float) -> float:
    """Standard logistic sigmoid phi: R -> (0, 1)."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)


def _phi_inv(mu: float) -> float:
    """Inverse of logistic sigmoid: (0, 1) -> R."""
    if not (0.0 < mu < 1.0):
        raise ValueError(f"Normalized coordinate mu must be in (0, 1), got {mu}")
    return math.log(mu / (1.0 - mu))


class OPNsScalar:
    """
    Object reference implementation of an OPNs scalar.
    Stores spectral coordinates (p, q), with exact conversions
    to internal (a, b) and normalized (mu, nu).
    """

    __slots__ = ("_p", "_q")

    def __init__(self, p: float, q: float) -> None:
        self._p = float(p)
        self._q = float(q)

    @classmethod
    def from_spectral(cls, p: float, q: float) -> "OPNsScalar":
        return cls(p, q)

    @classmethod
    def from_internal(cls, a: float, b: float) -> "OPNsScalar":
        """
        Construct from internal coordinates (a, b):
        p = -(a + b), q = a - b
        """
        p = -(float(a) + float(b))
        q = float(a) - float(b)
        return cls(p, q)

    @classmethod
    def from_normalized(cls, mu: float, nu: float) -> "OPNsScalar":
        """
        Construct from normalized coordinates (mu, nu) in (0, 1)^2:
        a = phi^-1(mu), b = phi^-1(nu)
        """
        a = _phi_inv(float(mu))
        b = _phi_inv(float(nu))
        return cls.from_internal(a, b)

    @classmethod
    def lift_real(cls, r: float) -> "OPNsScalar":
        """Spectral diagonal lift iota(r) = S^-1(r, r)."""
        return cls(float(r), float(r))

    @property
    def p(self) -> float:
        return self._p

    @property
    def q(self) -> float:
        return self._q

    @property
    def internal(self) -> Tuple[float, float]:
        """Returns internal coordinates (a, b)."""
        a = (self._q - self._p) / 2.0
        b = -(self._p + self._q) / 2.0
        return (a, b)

    @property
    def normalized(self) -> Tuple[float, float]:
        """Returns normalized coordinates (mu, nu) in (0, 1)^2."""
        a, b = self.internal
        return (_phi(a), _phi(b))

    def is_invertible(self) -> bool:
        """OPNs element is invertible iff both p != 0 and q != 0."""
        return self._p != 0.0 and self._q != 0.0

    def is_diagonal(self, tol: float = 1e-12) -> bool:
        return abs(self._p - self._q) <= tol

    def swap(self) -> "OPNsScalar":
        return OPNsScalar(self._q, self._p)

    def balance(self) -> "OPNsScalar":
        avg = (self._p + self._q) / 2.0
        return OPNsScalar(avg, avg)

    def __add__(self, other: Any) -> "OPNsScalar":
        if isinstance(other, (int, float)):
            other = OPNsScalar.lift_real(other)
        elif not isinstance(other, OPNsScalar):
            return NotImplemented
        return OPNsScalar(self._p + other._p, self._q + other._q)

    def __radd__(self, other: Any) -> "OPNsScalar":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "OPNsScalar":
        if isinstance(other, (int, float)):
            other = OPNsScalar.lift_real(other)
        elif not isinstance(other, OPNsScalar):
            return NotImplemented
        return OPNsScalar(self._p - other._p, self._q - other._q)

    def __rsub__(self, other: Any) -> "OPNsScalar":
        if isinstance(other, (int, float)):
            other = OPNsScalar.lift_real(other)
            return other - self
        return NotImplemented

    def __mul__(self, other: Any) -> "OPNsScalar":
        if isinstance(other, (int, float)):
            other = OPNsScalar.lift_real(other)
        elif not isinstance(other, OPNsScalar):
            return NotImplemented
        return OPNsScalar(self._p * other._p, self._q * other._q)

    def __rmul__(self, other: Any) -> "OPNsScalar":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "OPNsScalar":
        if isinstance(other, (int, float)):
            other = OPNsScalar.lift_real(other)
        elif not isinstance(other, OPNsScalar):
            return NotImplemented
        if other._p == 0.0 or other._q == 0.0:
            raise ZeroDivisionError(
                f"OPNs division requires both channels non-zero; got denominator (p={other._p}, q={other._q})"
            )
        return OPNsScalar(self._p / other._p, self._q / other._q)

    def __rtruediv__(self, other: Any) -> "OPNsScalar":
        if isinstance(other, (int, float)):
            other = OPNsScalar.lift_real(other)
            return other / self
        return NotImplemented

    def __neg__(self) -> "OPNsScalar":
        return OPNsScalar(-self._p, -self._q)

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, (int, float)):
            other = OPNsScalar.lift_real(other)
        if not isinstance(other, OPNsScalar):
            return False
        return math.isclose(self._p, other._p, abs_tol=1e-12) and math.isclose(
            self._q, other._q, abs_tol=1e-12
        )

    def __bool__(self) -> bool:
        raise TypeError(
            "Implicit bool(OPNsScalar) is strictly forbidden by spec/algebra_contract.md. "
            "Use explicit comparison or check is_invertible() / balance()."
        )

    def __float__(self) -> float:
        raise TypeError(
            "Implicit float(OPNsScalar) is strictly forbidden by spec/algebra_contract.md. "
            "To decode to scalar, use explicit decode_proba() or Balance operator."
        )

    def __repr__(self) -> str:
        return f"OPNsScalar(p={self._p:.6g}, q={self._q:.6g})"


class OPNsTensor:
    """
    Spectral native tensor implementation.
    Underlying array has shape [..., 2], where last axis index 0 is p, index 1 is q.
    """

    __slots__ = ("_data",)

    def __init__(self, data: Union[np.ndarray, Sequence, float, int]) -> None:
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim == 0:
            raise ValueError("OPNsTensor requires last dimension of size 2 for channels (p, q).")
        if arr.shape[-1] != 2:
            raise ValueError(
                f"OPNsTensor last dimension must be 2, but got shape {arr.shape}."
            )
        self._data = arr

    @classmethod
    def from_spectral(cls, p: np.ndarray, q: np.ndarray) -> "OPNsTensor":
        p_arr = np.asarray(p, dtype=np.float64)
        q_arr = np.asarray(q, dtype=np.float64)
        if p_arr.shape != q_arr.shape:
            p_arr, q_arr = np.broadcast_arrays(p_arr, q_arr)
        data = np.stack([p_arr, q_arr], axis=-1)
        return cls(data)

    @classmethod
    def lift_real(cls, r: Union[float, int, np.ndarray], shape: Optional[Tuple[int, ...]] = None) -> "OPNsTensor":
        """
        Lifts real values onto spectral diagonal: iota(r) = (r, r).
        """
        r_arr = np.asarray(r, dtype=np.float64)
        if shape is not None:
            r_arr = np.broadcast_to(r_arr, shape)
        data = np.stack([r_arr, r_arr], axis=-1)
        return cls(data)

    @classmethod
    def zeros(cls, shape: Tuple[int, ...]) -> "OPNsTensor":
        data = np.zeros((*shape, 2), dtype=np.float64)
        return cls(data)

    @classmethod
    def ones(cls, shape: Tuple[int, ...]) -> "OPNsTensor":
        data = np.ones((*shape, 2), dtype=np.float64)
        return cls(data)

    @classmethod
    def idempotent_ep(cls, shape: Tuple[int, ...]) -> "OPNsTensor":
        """Idempotent element e_p: (1, 0)."""
        data = np.zeros((*shape, 2), dtype=np.float64)
        data[..., 0] = 1.0
        return cls(data)

    @classmethod
    def idempotent_eq(cls, shape: Tuple[int, ...]) -> "OPNsTensor":
        """Idempotent element e_q: (0, 1)."""
        data = np.zeros((*shape, 2), dtype=np.float64)
        data[..., 1] = 1.0
        return cls(data)

    @property
    def data(self) -> np.ndarray:
        return self._data

    @property
    def p(self) -> np.ndarray:
        return self._data[..., 0]

    @property
    def q(self) -> np.ndarray:
        return self._data[..., 1]

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._data.shape[:-1]

    @property
    def ndim(self) -> int:
        return self._data.ndim - 1

    def is_invertible(self) -> np.ndarray:
        """Returns boolean mask where both channels are non-zero."""
        return (self.p != 0.0) & (self.q != 0.0)

    def is_diagonal(self, tol: float = 1e-12) -> np.ndarray:
        return np.abs(self.p - self.q) <= tol

    def swap(self) -> "OPNsTensor":
        """Channel swap: (p, q) -> (q, p)."""
        swapped = self._data[..., ::-1]
        return OPNsTensor(swapped.copy())

    def balance(self) -> "OPNsTensor":
        """
        Symmetric Balance operator: Balance(A) = iota((A_p + A_q) / 2).
        Returns diagonal tensor with mean of channels.
        """
        mean = np.mean(self._data, axis=-1, keepdims=True)
        data = np.repeat(mean, 2, axis=-1)
        return OPNsTensor(data)

    def decode_proba(self) -> np.ndarray:
        """
        Decodes spectral probabilities to standard real-valued probabilities:
        (P_p + P_q) / 2.0.
        """
        return np.mean(self._data, axis=-1)

    def sum(self, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> "OPNsTensor":
        if axis is None:
            # sum over all spatial dimensions, preserving channel dimension
            axes = tuple(range(self.ndim))
            res = np.sum(self._data, axis=axes, keepdims=keepdims)
        else:
            if isinstance(axis, int):
                if axis < 0:
                    axis = self.ndim + axis
                res = np.sum(self._data, axis=axis, keepdims=keepdims)
            else:
                axes = tuple(a if a >= 0 else self.ndim + a for a in axis)
                res = np.sum(self._data, axis=axes, keepdims=keepdims)
        return OPNsTensor(res)

    def __getitem__(self, item: Any) -> "OPNsTensor":
        if isinstance(item, tuple):
            full_item = item + (slice(None),)
        else:
            full_item = (item, slice(None))
        sub = self._data[full_item]
        return OPNsTensor(sub)

    def __setitem__(self, key: Any, value: Union["OPNsTensor", float, int]) -> None:
        if isinstance(key, tuple):
            full_key = key + (slice(None),)
        else:
            full_key = (key, slice(None))

        if isinstance(value, OPNsTensor):
            self._data[full_key] = value._data
        elif isinstance(value, (int, float)):
            lifted = OPNsTensor.lift_real(value)
            self._data[full_key] = lifted._data
        else:
            raise TypeError(f"Cannot assign type {type(value)} to OPNsTensor.")

    def __add__(self, other: Any) -> "OPNsTensor":
        if isinstance(other, (int, float, np.number)):
            other = OPNsTensor.lift_real(other, shape=self.shape)
        elif not isinstance(other, OPNsTensor):
            return NotImplemented
        return OPNsTensor(self._data + other._data)

    def __radd__(self, other: Any) -> "OPNsTensor":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "OPNsTensor":
        if isinstance(other, (int, float, np.number)):
            other = OPNsTensor.lift_real(other, shape=self.shape)
        elif not isinstance(other, OPNsTensor):
            return NotImplemented
        return OPNsTensor(self._data - other._data)

    def __rsub__(self, other: Any) -> "OPNsTensor":
        if isinstance(other, (int, float, np.number)):
            other = OPNsTensor.lift_real(other, shape=self.shape)
            return other - self
        return NotImplemented

    def __mul__(self, other: Any) -> "OPNsTensor":
        if isinstance(other, (int, float, np.number)):
            other = OPNsTensor.lift_real(other, shape=self.shape)
        elif not isinstance(other, OPNsTensor):
            return NotImplemented
        return OPNsTensor(self._data * other._data)

    def __rmul__(self, other: Any) -> "OPNsTensor":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "OPNsTensor":
        if isinstance(other, (int, float, np.number)):
            other = OPNsTensor.lift_real(other, shape=self.shape)
        elif not isinstance(other, OPNsTensor):
            return NotImplemented
        if np.any(other.p == 0.0) or np.any(other.q == 0.0):
            raise ZeroDivisionError(
                "OPNs division requires both channels strictly non-zero; encountered zero divisor in denominator."
            )
        return OPNsTensor(self._data / other._data)

    def __rtruediv__(self, other: Any) -> "OPNsTensor":
        if isinstance(other, (int, float, np.number)):
            other = OPNsTensor.lift_real(other, shape=self.shape)
            return other / self
        return NotImplemented

    def __neg__(self) -> "OPNsTensor":
        return OPNsTensor(-self._data)

    def __eq__(self, other: Any) -> np.ndarray:  # type: ignore[override]
        if isinstance(other, (int, float, np.number)):
            other = OPNsTensor.lift_real(other, shape=self.shape)
        if not isinstance(other, OPNsTensor):
            return False  # type: ignore[return-value]
        return np.isclose(self.p, other.p, atol=1e-12) & np.isclose(self.q, other.q, atol=1e-12)

    def __bool__(self) -> bool:
        raise TypeError(
            "Implicit bool(OPNsTensor) is strictly forbidden by spec/algebra_contract.md. "
            "Use explicit channel conditions or mask analysis."
        )

    def __float__(self) -> float:
        raise TypeError(
            "Implicit float(OPNsTensor) is strictly forbidden by spec/algebra_contract.md. "
            "Use decode_proba() or Balance."
        )

    def __repr__(self) -> str:
        return f"OPNsTensor(shape={self.shape}, data=\n{self._data})"


# Core function lifts
def lift_real(r: Union[float, int, np.ndarray], shape: Optional[Tuple[int, ...]] = None) -> OPNsTensor:
    return OPNsTensor.lift_real(r, shape=shape)


def zero_scalar() -> OPNsScalar:
    return OPNsScalar(0.0, 0.0)


def one_scalar() -> OPNsScalar:
    return OPNsScalar(1.0, 1.0)


def idempotent_ep_scalar() -> OPNsScalar:
    return OPNsScalar(1.0, 0.0)


def idempotent_eq_scalar() -> OPNsScalar:
    return OPNsScalar(0.0, 1.0)


def swap_scalar(x: OPNsScalar) -> OPNsScalar:
    return x.swap()


def balance_scalar(x: OPNsScalar) -> OPNsScalar:
    return x.balance()


def exp_opns(x: Union[OPNsScalar, OPNsTensor]) -> Union[OPNsScalar, OPNsTensor]:
    if isinstance(x, OPNsScalar):
        return OPNsScalar(math.exp(x.p), math.exp(x.q))
    elif isinstance(x, OPNsTensor):
        return OPNsTensor(np.exp(x.data))
    raise TypeError(f"Unsupported type {type(x)} for exp_opns")


def log_opns(x: Union[OPNsScalar, OPNsTensor], eps: float = 1e-15) -> Union[OPNsScalar, OPNsTensor]:
    if isinstance(x, OPNsScalar):
        if x.p <= 0.0 or x.q <= 0.0:
            raise ValueError(f"log_opns domain error: both channels must be > 0, got p={x.p}, q={x.q}")
        return OPNsScalar(math.log(x.p), math.log(x.q))
    elif isinstance(x, OPNsTensor):
        if np.any(x.data <= 0.0):
            raise ValueError("log_opns domain error: both channels must be > 0.")
        return OPNsTensor(np.log(x.data))
    raise TypeError(f"Unsupported type {type(x)} for log_opns")


def sigmoid_opns(x: Union[OPNsScalar, OPNsTensor]) -> Union[OPNsScalar, OPNsTensor]:
    if isinstance(x, OPNsScalar):
        return OPNsScalar(_phi(x.p), _phi(x.q))
    elif isinstance(x, OPNsTensor):
        d = x.data
        pos_mask = d >= 0
        res = np.empty_like(d)
        res[pos_mask] = 1.0 / (1.0 + np.exp(-d[pos_mask]))
        exp_neg = np.exp(d[~pos_mask])
        res[~pos_mask] = exp_neg / (1.0 + exp_neg)
        return OPNsTensor(res)
    raise TypeError(f"Unsupported type {type(x)} for sigmoid_opns")


def softplus_opns(x: Union[OPNsScalar, OPNsTensor]) -> Union[OPNsScalar, OPNsTensor]:
    """Numerically stable softplus: ln(1 + e^z)."""
    if isinstance(x, OPNsScalar):
        sp_p = math.log1p(math.exp(-abs(x.p))) + max(x.p, 0.0)
        sp_q = math.log1p(math.exp(-abs(x.q))) + max(x.q, 0.0)
        return OPNsScalar(sp_p, sp_q)
    elif isinstance(x, OPNsTensor):
        d = x.data
        res = np.log1p(np.exp(-np.abs(d))) + np.maximum(d, 0.0)
        return OPNsTensor(res)
    raise TypeError(f"Unsupported type {type(x)} for softplus_opns")


def xlogx_opns(x: Union[OPNsScalar, OPNsTensor]) -> Union[OPNsScalar, OPNsTensor]:
    """Continuous extension of x * ln(x), with 0 * ln(0) = 0."""
    if isinstance(x, OPNsScalar):
        val_p = x.p * math.log(x.p) if x.p > 0.0 else 0.0
        val_q = x.q * math.log(x.q) if x.q > 0.0 else 0.0
        return OPNsScalar(val_p, val_q)
    elif isinstance(x, OPNsTensor):
        d = x.data
        res = np.zeros_like(d)
        pos = d > 0.0
        res[pos] = d[pos] * np.log(d[pos])
        return OPNsTensor(res)
    raise TypeError(f"Unsupported type {type(x)} for xlogx_opns")


def sqrt_opns(x: Union[OPNsScalar, OPNsTensor]) -> Union[OPNsScalar, OPNsTensor]:
    if isinstance(x, OPNsScalar):
        if x.p < 0.0 or x.q < 0.0:
            raise ValueError("sqrt_opns domain error: channels must be non-negative")
        return OPNsScalar(math.sqrt(x.p), math.sqrt(x.q))
    elif isinstance(x, OPNsTensor):
        if np.any(x.data < 0.0):
            raise ValueError("sqrt_opns domain error: channels must be non-negative")
        return OPNsTensor(np.sqrt(x.data))
    raise TypeError(f"Unsupported type {type(x)} for sqrt_opns")


def clip_opns(
    x: Union[OPNsScalar, OPNsTensor],
    min_val: float,
    max_val: float,
) -> Union[OPNsScalar, OPNsTensor]:
    if isinstance(x, OPNsScalar):
        return OPNsScalar(
            min(max(x.p, min_val), max_val),
            min(max(x.q, min_val), max_val),
        )
    elif isinstance(x, OPNsTensor):
        return OPNsTensor(np.clip(x.data, min_val, max_val))
    raise TypeError(f"Unsupported type {type(x)} for clip_opns")
