"""Scalar heat sensitivities and independent normalized co-design objectives."""

from dataclasses import replace

import numpy as np

from ..backends.scipy_sparse import solve_many
from ..physics.thermal import recover_heat, solve_heat
from .gradients import Aggregate, combine, load_arrays, make_evaluator


def thermal_design(d, heat):
    return replace(d, system=heat, power=heat.spec.penalty, floor=heat.spec.floor)


def make_heat_evaluator(d, method="analytical"):
    heat = d.system
    if method == "jax-sparse":
        from ..backends.jax_sparse import build_implicit

        fn = build_implicit(d, heat.force[:, None], np.ones(1), recovery=recover_heat)
    elif method == "jax":
        from ..backends.jax_dense import build_autodiff

        dense = build_autodiff(d)
    elif method != "analytical":
        raise ValueError("unknown thermal gradient")

    def evaluate(x):
        if method == "jax-sparse":
            states, g = fn(x)
            return states[0], g
        rho = d.physical(x)
        state = solve_heat(heat, d.scale(rho))
        if method == "jax":
            val, g = dense(x)
            if not np.isclose(val, state.compliance, rtol=1.0e-7, atol=0.0):
                raise ArithmeticError("thermal objectives differ")
        else:
            slope = (1 - d.floor) * d.power * rho ** (d.power - 1)
            g = -(d.H.T @ (slope * state.solid_element_work))
        return state, g

    return evaluate


def joint_evaluator(d, hd, method, cases, thermal_weight):
    """The two states only share density. Loads do not depend on temperature."""
    f, w = load_arrays(d, cases)
    m_ref = combine(solve_many(d.system, None, f), w).compliance
    t_ref = solve_heat(hd.system).compliance
    m_eval = make_evaluator(d, method, cases)
    t_eval = make_heat_evaluator(hd, method)

    def evaluate(x):
        grad = np.zeros_like(x, dtype=float)
        value = residual = 0.0
        terms = []
        for fn, weight, ref in [
            (m_eval, 1 - thermal_weight, m_ref),
            (t_eval, thermal_weight, t_ref),
        ]:
            state, g = fn(x)
            terms.append(state.compliance)
            grad += weight * g / ref
            value += weight * state.compliance / ref
            residual = max(residual, state.residual)
        return Aggregate(value, residual, tuple(terms)), grad

    return evaluate, (m_ref, t_ref)
