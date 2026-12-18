"""Minimum dissipation sensitivities for imposed velocities and fixed flux."""

from dataclasses import dataclass

import numpy as np

from ..optimization.design import density_filter
from ..physics.elasticity import check_number
from ..physics.flow import FlowGrid, blocks, solve_flow


@dataclass(frozen=True)
class FluidDesign:
    system: FlowGrid
    H: object

    @property
    def volume_gradient(self):
        return np.asarray(self.H.sum(axis=0)).ravel() / self.system.size

    def physical(self, x):
        x = np.asarray(x, float)
        if x.shape != (self.system.size,) or not np.all((x >= 0) & (x <= 1)):
            raise ValueError("invalid design")
        return self.H @ x


def fluid_design(s, radius=1.4):
    check_number(radius, "radius")
    if radius <= 0:
        raise ValueError("radius must be positive")
    y, x = np.indices((s.model.ny, s.model.nx))
    c = np.column_stack([(x.ravel() + 0.5) * s.dx, (y.ravel() + 0.5) * s.dy])
    return FluidDesign(s, density_filter(c, radius * min(s.dx, s.dy)))


def flow_evaluator(d, method="analytical"):
    s = d.system
    system = blocks(s)
    if method != "analytical":
        from ..backends.jax_flow import build_flow_ad

        ad = build_flow_ad(d, method, system)

    def evaluate(x):
        rho = d.physical(x)
        state = solve_flow(s, rho, system)
        if method == "analytical":
            # Variations of the minimizing velocity are divergence-free with zero boundary data.
            grad = d.H.T @ (s.derivative(rho) * (s.weights.T @ (state.velocity**2)))
        else:
            value, grad = ad(x)
            if not np.isclose(state.compliance, value, rtol=1e-8, atol=0):
                raise ArithmeticError("flow objective mismatch")
        return state, grad

    return evaluate
