"""
OPNs Algebra Module
Implements spectral native tensor representation and object reference representation
adhering strictly to spec/algebra_contract.md.
"""

from .base import (
    OPNsScalar,
    OPNsTensor,
    lift_real,
    zero_scalar,
    one_scalar,
    idempotent_ep_scalar,
    idempotent_eq_scalar,
    balance_scalar,
    swap_scalar,
    exp_opns,
    log_opns,
    sigmoid_opns,
    softplus_opns,
    xlogx_opns,
    sqrt_opns,
    clip_opns,
)

__all__ = [
    "OPNsScalar",
    "OPNsTensor",
    "lift_real",
    "zero_scalar",
    "one_scalar",
    "idempotent_ep_scalar",
    "idempotent_eq_scalar",
    "balance_scalar",
    "swap_scalar",
    "exp_opns",
    "log_opns",
    "sigmoid_opns",
    "softplus_opns",
    "xlogx_opns",
    "sqrt_opns",
    "clip_opns",
]
