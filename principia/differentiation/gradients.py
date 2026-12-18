"""Filter-aware fixed-force compliance sensitivities."""

from dataclasses import dataclass

import numpy as np

from ..backends.scipy_sparse import solve_many
from ..physics.loads import prepare_loads


@dataclass(frozen=True)
class Aggregate:
    compliance: float
    residual: float
    per_case: tuple


def combine(states, weights):
    values = tuple(a.compliance for a in states)
    return Aggregate(float(weights @ values), max(a.residual for a in states), values)


def load_arrays(d, cases):
    if cases is None:
        return d.system.force[:, None], np.ones(1)
    return prepare_loads(d.system, cases)


def objective(d, x, cases=None):
    f, w = load_arrays(d, cases)
    return combine(solve_many(d.system, d.scale(d.physical(x)), f), w).compliance


def analytical(d, x, cases=None):
    return make_evaluator(d, "analytical", cases)(x)


def central_difference(d, x, h=1e-5, cases=None):
    """Expensive reference for small, interior test cases only."""
    x = np.array(x, float)
    if not np.isfinite(h) or h <= 0 or x.min() < h or x.max() > 1 - h:
        raise ValueError(
            "central differences require an interior point and positive step"
        )
    result = np.empty_like(x)
    for i in range(len(x)):
        step = np.zeros_like(x)
        step[i] = h
        result[i] = (objective(d, x + step, cases) - objective(d, x - step, cases)) / (
            2 * h
        )
    return result


def make_evaluator(d, method="analytical", cases=None):
    """Keep the original single-load Solution API when cases is omitted."""
    f, w = load_arrays(d, cases)
    if method == "jax-sparse":
        from ..backends.jax_sparse import build_implicit

        sparse_ad = build_implicit(d, f, w)
    elif method == "jax":
        from ..backends.jax_dense import build_autodiff

        dense_ad = build_autodiff(d, f, w)
    elif method != "analytical":
        raise ValueError("unknown gradient engine")

    def evaluate(x):
        if method == "jax-sparse":
            states, grad = sparse_ad(x)
        else:
            rho = d.physical(x)
            states = solve_many(d.system, d.scale(rho), f)
            if method == "analytical":
                work = sum(wi * a.solid_element_work for wi, a in zip(w, states))
                derivative = d.power * (1.0 - d.floor) * rho ** (d.power - 1)
                grad = -(d.H.T @ (derivative * work))
            else:
                value, grad = dense_ad(x)
                if not np.isclose(
                    value, combine(states, w).compliance, rtol=1.0e-7, atol=0.0
                ):
                    raise ArithmeticError("sparse and dense objective values differ")
        return (states[0] if cases is None else combine(states, w)), grad

    return evaluate
