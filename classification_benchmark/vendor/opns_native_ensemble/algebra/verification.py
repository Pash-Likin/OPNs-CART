"""
OPNs Algebra Verification Suite
Implements formal contract tests and checks for dual-backend equivalence,
diagonal closure, zero divisors, and boundary rules.
"""

import math
from typing import Dict, Tuple
import numpy as np
from .base import (
    OPNsScalar,
    OPNsTensor,
    zero_scalar,
    one_scalar,
    idempotent_ep_scalar,
    idempotent_eq_scalar,
    balance_scalar,
    swap_scalar,
    lift_real,
    exp_opns,
    log_opns,
    sigmoid_opns,
    softplus_opns,
    xlogx_opns,
)


def verify_dual_backend_consistency(
    p_val: float, q_val: float, r_val: float
) -> Dict[str, bool]:
    """
    Verifies that object reference (OPNsScalar) and spectral native (OPNsTensor)
    yield identical results across all basic operations and functions.
    """
    s1 = OPNsScalar(p_val, q_val)
    s2 = OPNsScalar.lift_real(r_val)

    t1 = OPNsTensor([[p_val, q_val]])
    t2 = OPNsTensor.lift_real(r_val, shape=(1,))

    results = {}

    # Addition
    add_s = s1 + s2
    add_t = t1 + t2
    results["add"] = np.isclose(add_s.p, add_t.p[0]) and np.isclose(add_s.q, add_t.q[0])

    # Subtraction
    sub_s = s1 - s2
    sub_t = t1 - t2
    results["sub"] = np.isclose(sub_s.p, sub_t.p[0]) and np.isclose(sub_s.q, sub_t.q[0])

    # Multiplication
    mul_s = s1 * s2
    mul_t = t1 * t2
    results["mul"] = np.isclose(mul_s.p, mul_t.p[0]) and np.isclose(mul_s.q, mul_t.q[0])

    # Division (if invertible)
    if s2.is_invertible():
        div_s = s1 / s2
        div_t = t1 / t2
        results["div"] = np.isclose(div_s.p, div_t.p[0]) and np.isclose(div_s.q, div_t.q[0])
    else:
        results["div"] = True

    # Balance
    bal_s = s1.balance()
    bal_t = t1.balance()
    results["balance"] = np.isclose(bal_s.p, bal_t.p[0]) and np.isclose(bal_s.q, bal_t.q[0])

    # Sigmoid
    sig_s = sigmoid_opns(s1)
    sig_t = sigmoid_opns(t1)
    results["sigmoid"] = np.isclose(sig_s.p, sig_t.p[0]) and np.isclose(sig_s.q, sig_t.q[0])

    # Softplus
    sp_s = softplus_opns(s1)
    sp_t = softplus_opns(t1)
    results["softplus"] = np.isclose(sp_s.p, sp_t.p[0]) and np.isclose(sp_s.q, sp_t.q[0])

    return results


def verify_idempotents_and_zero_divisors() -> Dict[str, bool]:
    """
    Formally checks the properties of e_p and e_q:
    1. e_p + e_q == ONE
    2. e_p * e_q == ZERO (zero divisor behavior)
    3. e_p * e_p == e_p, e_q * e_q == e_q (idempotence)
    """
    ep_s = idempotent_ep_scalar()
    eq_s = idempotent_eq_scalar()
    one_s = one_scalar()
    zero_s = zero_scalar()

    ep_t = OPNsTensor.idempotent_ep(shape=(1,))
    eq_t = OPNsTensor.idempotent_eq(shape=(1,))
    one_t = OPNsTensor.ones(shape=(1,))
    zero_t = OPNsTensor.zeros(shape=(1,))

    results = {
        "scalar_sum_is_one": (ep_s + eq_s) == one_s,
        "scalar_prod_is_zero": (ep_s * eq_s) == zero_s,
        "scalar_ep_idempotent": (ep_s * ep_s) == ep_s,
        "scalar_eq_idempotent": (eq_s * eq_s) == eq_s,
        "tensor_sum_is_one": bool(np.all((ep_t + eq_t) == one_t)),
        "tensor_prod_is_zero": bool(np.all((ep_t * eq_t) == zero_t)),
        "tensor_ep_idempotent": bool(np.all((ep_t * ep_t) == ep_t)),
        "tensor_eq_idempotent": bool(np.all((eq_t * eq_t) == eq_t)),
    }
    return results


def verify_diagonal_closure(val_a: float, val_b: float) -> Dict[str, bool]:
    """
    Verifies that diagonal inputs produce strictly diagonal outputs:
    iota(a) + iota(b) == iota(a + b)
    iota(a) * iota(b) == iota(a * b)
    """
    a_s = OPNsScalar.lift_real(val_a)
    b_s = OPNsScalar.lift_real(val_b)

    sum_s = a_s + b_s
    mul_s = a_s * b_s

    a_t = OPNsTensor.lift_real(val_a, shape=(1,))
    b_t = OPNsTensor.lift_real(val_b, shape=(1,))

    sum_t = a_t + b_t
    mul_t = a_t * b_t

    return {
        "scalar_sum_diagonal": sum_s.is_diagonal() and math.isclose(sum_s.p, val_a + val_b),
        "scalar_mul_diagonal": mul_s.is_diagonal() and math.isclose(mul_s.p, val_a * val_b),
        "tensor_sum_diagonal": bool(np.all(sum_t.is_diagonal())) and np.isclose(sum_t.p[0], val_a + val_b),
        "tensor_mul_diagonal": bool(np.all(mul_t.is_diagonal())) and np.isclose(mul_t.p[0], val_a * val_b),
    }
