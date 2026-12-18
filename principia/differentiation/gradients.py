"""Gradients with respect to the unfiltered design, including the filter chain rule."""

import numpy as np

from ..backends.scipy_sparse import solve


def objective(d, x):
    return solve(d.system, d.scale(d.physical(x))).compliance


def analytical(d, x):
    r = d.physical(x)
    state = solve(d.system, d.scale(r))
    derivative = d.power * (1 - d.floor) * r ** (d.power - 1)
    return state, -(d.H.T @ (derivative * state.solid_element_work))


def central_difference(d, x, h=1e-5):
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
        result[i] = (objective(d, x + step) - objective(d, x - step)) / (2 * h)
    return result


def make_evaluator(d, method="analytical"):
    """Build a callable returning the full sparse state and the selected gradient."""
    if method == "analytical":
        return lambda x: analytical(d, x)
    if method != "jax":
        raise ValueError("unknown gradient engine")
    from ..backends.jax_dense import build_autodiff

    evaluate_ad = build_autodiff(d)

    def evaluate(x):
        # The AD derivative drives OC. The sparse solve checks the value and residual.
        state = solve(d.system, d.scale(d.physical(x)))
        value, grad = evaluate_ad(x)
        if not np.isclose(value, state.compliance, rtol=1.0e-7, atol=0.0):
            raise ArithmeticError("sparse and dense objective values differ")
        return state, grad

    return evaluate
