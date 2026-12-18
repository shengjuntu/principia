"""Analytical channel, incompressibility and derivative cross-checks."""

import itertools

import numpy as np

from ..differentiation.flow import flow_evaluator, fluid_design
from ..physics.flow import Channel, prepare_flow, solve_flow


def straight_channel(ny):
    s = prepare_flow(Channel(nx=ny * 2, ny=ny, ports="full"))
    m = s.model
    a = solve_flow(s)
    profile = a.velocity[s.u[:, m.nx // 2]]
    y = (np.arange(ny) + 0.5) * s.dy
    exact = 6 * y * (1 - y)
    expected = 12 * m.width_mm / m.height_mm
    p = a.pressure.reshape(ny, m.nx)
    # Area mean pressure in end-adjacent cell columns, accounting for half-cell offsets.
    dp = float(np.mean(p[:, 0] - p[:, -1])) * m.nx / (m.nx - 1)
    return {
        "nx": m.nx,
        "ny": ny,
        "profile_relative": float(
            np.linalg.norm(profile - exact) / np.linalg.norm(exact)
        ),
        "analytic_drop_pa": m.pressure * expected,
        "extrapolated_drop_pa": m.pressure * dp,
        "drop_relative": abs(dp / expected - 1),
        "analytic_power_nw": m.power * expected,
        "power_nw": m.power * a.compliance,
        "power_relative": abs(a.compliance / expected - 1),
        "section_error": a.section_error,
        "residual": a.residual,
    }


def verify_flow(with_jax=False):
    rows = [straight_channel(n) for n in [6, 12, 24, 48]]
    s = prepare_flow(Channel(nx=8, ny=12, ports="offset", width_mm=0.7))
    d = fluid_design(s)
    x = np.linspace(0.2, 0.75, s.size)
    ev = flow_evaluator(d)
    a, g = ev(x)
    h = 1e-5
    num = np.array(
        [
            (ev(x + e)[0].compliance - ev(x - e)[0].compliance) / (2 * h)
            for e in h * np.eye(len(x))
        ]
    )
    errors = {"central_difference": float(np.linalg.norm(num - g) / np.linalg.norm(g))}
    flags = {
        "poiseuille": all(
            rows[-1][k] < 0.002
            and all(b[k] < a[k] for a, b in itertools.pairwise(rows))
            for k in ("drop_relative", "power_relative", "profile_relative")
        ),
        "stokes_equilibrium": max([a.residual] + [r["residual"] for r in rows]) < 1e-8,
        "flow_gradient": errors["central_difference"] < 1e-6,
    }
    if with_jax:
        for method in ("jax", "jax-sparse"):
            _, ad = flow_evaluator(d, method)(x)
            errors[method] = float(np.linalg.norm(ad - g) / np.linalg.norm(g))
        flags["flow_ad"] = max(errors["jax"], errors["jax-sparse"]) < 1e-8
    return {"poiseuille": rows, "derivatives": errors}, flags
