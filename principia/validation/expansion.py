"""Thermal patch tests, load symmetry and a coupled derivative reference."""

from dataclasses import replace

import numpy as np

from ..differentiation.expansion import drift_adjoint, drift_dense_ad
from ..differentiation.thermal import thermal_design
from ..optimization.design import create_design
from ..physics.elasticity import Model, prepare
from ..physics.expansion import probe, solve_expanded
from ..physics.thermal import Thermal, prepare_heat, solve_heat


def verify_expansion(with_jax=False):
    m = Model(width=48.0, height=24.0, nx=8, ny=4, loading="patch", patch_width=6.0)
    s = prepare(m)
    alpha = 23.0e-6
    dt = 30.0
    uniform = np.full(len(s.grid.xy), dt)

    def support(fixed):
        return replace(
            s,
            force=np.zeros_like(s.force),
            fixed=fixed,
            free=np.setdiff1d(np.arange(len(s.force)), fixed),
        )

    # Anchor one corner and suppress the rigid rotation only.
    free = solve_expanded(support(np.array([0, 1, 2 * m.nx + 1])), uniform, alpha)
    expected = s.grid.xy * alpha * dt
    error_free = float(np.max(abs(free.displacement.reshape(-1, 2) - expected)))
    x, y = s.grid.xy.T
    boundary = np.flatnonzero((x == 0) | (x == m.width) | (y == 0) | (y == m.height))
    fixed = (2 * boundary[:, None] + np.arange(2)).ravel()
    held = solve_expanded(support(fixed), uniform, alpha)
    stress = -m.young * alpha * dt / (1 - m.nu)
    error_fixed = float(np.max(abs(held.stress - [stress, stress, 0.0])))
    spec = Thermal(power_w=6, source_width=5.0, penalty=2.2)
    heat = prepare_heat(s, spec, offset=-8.0)
    d = create_design(s, radius=1.7, power=2.8)
    hd = thermal_design(d, heat)
    design = np.linspace(0.33, 0.86, s.size)
    val, g = drift_adjoint(d, heat, alpha, design)

    def evaluate(z):
        rho = d.physical(z)
        t = solve_heat(heat, hd.scale(rho))
        sol = solve_expanded(s, t.rise, alpha, d.scale(rho))
        return float(probe(s)[1] @ sol.displacement)

    h = 1e-5
    fd = np.array(
        [
            (evaluate(design + step) - evaluate(design - step)) / (2 * h)
            for step in np.eye(s.size) * h
        ]
    )
    derivative_error = float(np.linalg.norm(fd - g) / np.linalg.norm(g))
    result = {
        "free_max_error_mm": error_free,
        "free_max_stress_mpa": float(np.max(abs(free.stress))),
        "held_reference_mpa": stress,
        "held_max_error_mpa": error_fixed,
        "vertical_mm": val,
        "fd_relative": derivative_error,
        "jax_relative": None,
    }
    flags = {
        "free_expansion": error_free < 1e-10 and result["free_max_stress_mpa"] < 1e-8,
        "restrained_expansion": error_fixed < 1e-8,
        "drift_gradient": derivative_error < 1e-6
        and abs(val - evaluate(design)) < 1e-11,
    }
    if with_jax:
        v, ad = drift_dense_ad(d, heat, alpha, design)
        result["jax_relative"] = float(np.linalg.norm(ad - g) / np.linalg.norm(g))
        flags["drift_ad"] = abs(v - val) < 1e-10 and result["jax_relative"] < 1e-8
    return result, flags
