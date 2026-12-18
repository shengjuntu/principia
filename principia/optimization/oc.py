"""Volume-constrained optimality criteria for fixed-load compliance."""

from dataclasses import dataclass

import numpy as np

from ..differentiation.gradients import make_evaluator
from ..physics.elasticity import check_number
from .mma import MovingAsymptotes


@dataclass(frozen=True)
class Parameters:
    fraction: float = 0.4
    iterations: int = 80
    move: float = 0.18
    tolerance: float = 0.003
    gradient: str = "analytical"
    optimizer: str = "oc"

    def __post_init__(self):
        if self.optimizer not in ("oc", "mma"):
            raise ValueError("optimizer must be oc or mma")
        if self.gradient not in ("analytical", "jax", "jax-sparse"):
            raise ValueError("gradient must be analytical, jax or jax-sparse")
        for k in ("fraction", "move", "tolerance"):
            check_number(getattr(self, k), k)
        if (
            not 0.001 < self.fraction < 1
            or not 0 < self.move <= 1
            or not 0 < self.tolerance < 1
        ):
            raise ValueError("check fraction, move and tolerance")
        if type(self.iterations) is not int or self.iterations < 1:
            raise ValueError("iterations must be a positive integer")


@dataclass(frozen=True)
class Step:
    index: int
    x: np.ndarray
    rho: np.ndarray
    value: float
    change: float
    residual: float
    converged: bool
    per_case: tuple


def update(x, g, dv, params):
    """Bisection enforces mean(H @ x_new), not mean(x_new)."""
    lower = np.maximum(x - params.move, 0.001)
    upper = np.minimum(x + params.move, 1.0)
    benefit = np.maximum(-g / dv, 1e-30)
    right = float(benefit.max()) * 2.0
    left = 0.0
    for _ in range(110):
        lam = (left + right) * 0.5
        trial = np.clip(x * np.sqrt(benefit / lam), lower, upper)
        err = float(dv @ trial) - params.fraction
        if abs(err) < 1.0e-11:
            return trial
        if err > 0:
            left = lam
        else:
            right = lam
    raise ArithmeticError("volume multiplier did not converge")


def optimize(d, params=Parameters(), cases=None):
    """Yield every evaluated state, including the initial and final iterates."""
    yield from iterate(d, params, make_evaluator(d, params.gradient, cases))


def iterate(d, params, evaluate, *, initial=None):
    """Use one state history per experiment and a shared volume constraint."""
    updater = MovingAsymptotes().update if params.optimizer == "mma" else update
    x = np.full(d.system.size, params.fraction, dtype=float)
    dv = d.volume_gradient
    if initial is not None:
        x = np.array(initial, dtype=float, copy=True)
        if (
            x.shape != dv.shape
            or not np.all((x >= 0.001) & (x <= 1.0))
            or abs(dv @ x - params.fraction) > 1e-9
        ):
            raise ValueError("initial design must satisfy bounds and physical volume")
    change = 0.0
    for i in range(params.iterations + 1):
        state, grad = evaluate(x)
        if (
            not np.all(np.isfinite(grad))
            or not np.isfinite([state.compliance, state.residual]).all()
            or state.residual > 1e-5
        ):
            raise ArithmeticError("check stiffness, supports and residual")
        done = i > 0 and change < params.tolerance
        yield Step(
            i,
            x.copy(),
            d.physical(x),
            state.compliance,
            change,
            state.residual,
            done,
            getattr(state, "per_case", (state.compliance,)),
        )
        if done or i == params.iterations:
            break
        new = updater(x, grad, dv, params)
        change = float(np.max(abs(x - new)))
        x = new
