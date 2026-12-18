"""Verification suite for physical residuals, mesh refinement and design derivatives."""

import itertools
from dataclasses import replace

import numpy as np

from ..backends.scipy_sparse import solve
from ..differentiation.gradients import (
    analytical,
    central_difference,
    make_evaluator,
    objective,
)
from ..optimization.design import create_design
from ..physics.directional import directional_compliance, survey
from ..physics.elasticity import Model, beam_tip, prepare
from ..physics.loads import LoadCase


def norm_error(x, ref):
    return float(np.linalg.norm(x - ref) / max(np.linalg.norm(ref), 1e-30))


def metrics(s, a):
    f = s.force.reshape(-1, 2)
    x, y = s.grid.xy.T
    r = a.reactions.reshape(-1, 2)
    q = f + r
    moment = x @ q[:, 1] - y @ q[:, 0]
    return {
        "cells": s.size,
        "dofs": len(s.force),
        "compliance": a.compliance,
        "energy": a.strain_energy,
        "residual": a.residual,
        "work_error": abs(a.compliance - 2 * a.strain_energy)
        / max(abs(a.compliance), 1e-30),
        "force_error": float(
            np.linalg.norm(q.sum(axis=0)) / np.linalg.norm(f, axis=1).sum()
        ),
        "moment_error": abs(float(moment)) / (s.model.width * s.model.load),
        "reaction_y": float(r[:, 1].sum()),
        "weighted_tip": a.compliance / s.model.load,
    }


def bending_check(ny):
    """Plane-stress manufactured solution with nu=0, pure end bending.
    Exact u_x = -k*x*y, u_y = k*x^2/2 (y measured from the neutral axis).
    At the right boundary t_x = -E*k*y, discretized by consistent nodal loads.
    """
    m = Model(nx=4 * ny, ny=ny, width=96.0, height=24.0, nu=0.0)
    s = prepare(m)
    k = -1e-4
    x, y = s.grid.xy.T
    y = y - 0.5 * m.height
    exact = np.column_stack((-k * x * y, 0.5 * k * x * x)).ravel()
    f = np.zeros_like(s.force)
    idx = np.flatnonzero(x == m.width)
    for a, b in itertools.pairwise(idx):
        w = -m.young * k * (y[b] - y[a]) * m.thickness / 6
        f[2 * a] += w * (2 * y[a] + y[b])
        f[2 * b] += w * (y[a] + 2 * y[b])
    result = solve(replace(s, force=f))
    return {
        "ny": ny,
        "relative_error": norm_error(result.displacement, exact),
        "residual": result.residual,
    }


def check_derivatives(with_jax=False):
    s = prepare(Model(nx=10, ny=5, width=48.0))
    d = create_design(s)
    x = np.linspace(0.30, 0.75, s.size)
    state, hand = analytical(d, x)
    fd = central_difference(d, x)
    result = {
        "cells": s.size,
        "shape": [10, 5],
        "step": 1.0e-5,
        "x": x.tolist(),
        "objective": state.compliance,
        "hand": hand.tolist(),
        "fd": fd.tolist(),
        "fd_relative": norm_error(fd, hand),
        "jax_relative": None,
    }
    if with_jax:
        from ..backends.jax_dense import autodiff

        value, auto = autodiff(d, x)
        sparse_state, implicit = make_evaluator(d, "jax-sparse")(x)
        result.update(
            implicit=implicit.tolist(),
            implicit_relative=norm_error(implicit, hand),
            implicit_value_error=abs(sparse_state.compliance / state.compliance - 1),
        )
        result.update(
            jax=auto.tolist(),
            jax_objective=value,
            jax_relative=norm_error(auto, hand),
            jax_value_error=abs(value / state.compliance - 1),
        )
    return result


def check_multiple(with_jax=False):
    s = prepare(
        Model(nx=60, ny=60, shape="bracket", width=100.0, height=100.0, loading="patch")
    )
    d = create_design(s, radius=1.65)
    x = np.linspace(0.30, 0.75, s.size)
    cases = (LoadCase(0), LoadCase(90, 2))
    state, g = analytical(d, x, cases)
    sweep = survey(s, d.scale(d.physical(x)))
    actual = objective(d, x, (LoadCase(-37),))
    prediction = directional_compliance(sweep["matrix_Nmm"], -37)
    v = np.linspace(-0.9, 0.8, s.size)
    h = 1.0e-5
    delta = (objective(d, x + h * v, cases) - objective(d, x - h * v, cases)) / (2 * h)
    result = {
        "dofs": len(s.force),
        "cells": s.size,
        "objective": state.compliance,
        "sweep_relative": abs(float(prediction) / actual - 1.0),
        "reciprocity_error": sweep["reciprocity_error"],
        "directional_fd_relative": abs(float(delta / (g @ v)) - 1.0),
        "residual": state.residual,
        "implicit_relative": None,
    }
    if with_jax:
        ad, grad = make_evaluator(d, "jax-sparse", cases)(x)
        result.update(
            implicit_relative=norm_error(grad, g),
            implicit_value_error=abs(ad.compliance / state.compliance - 1.0),
            implicit_residual=ad.residual,
        )
    return result


def verify(with_jax=False):
    beam = []
    for n in (2, 4, 8, 16):
        m = Model(nx=n * 10, ny=n)
        s = prepare(m)
        row = metrics(s, solve(s))
        row.update(
            nx=m.nx,
            ny=m.ny,
            reference=beam_tip(m),
            discrepancy=row["weighted_tip"] / beam_tip(m) - 1.0,
        )
        beam.append(row)
    bending = [bending_check(n) for n in [2, 4, 8, 16]]
    gradients = check_derivatives(with_jax)
    from .expansion import verify_expansion
    from .flow import verify_flow
    from .heat import verify_heat

    heat, heat_flags = verify_heat(with_jax)
    flow, flow_flags = verify_flow(with_jax)
    expansion, expansion_flags = verify_expansion(with_jax)
    multi = check_multiple(with_jax)
    flags = {
        **heat_flags,
        **flow_flags,
        **expansion_flags,
        "multi_gradient": multi["directional_fd_relative"] < 1.0e-5,
        "directional_response": max(
            multi[k] for k in ("sweep_relative", "reciprocity_error", "residual")
        )
        < 1.0e-7,
        "equilibrium": all(
            max(r[k] for k in ("force_error", "moment_error", "residual", "work_error"))
            < 1.0e-7
            for r in beam
        ),
        "beam_approximation": abs(beam[-1]["discrepancy"]) < 0.015,
        "bending_convergence": all(
            b["relative_error"] < a["relative_error"] * 0.45
            for a, b in itertools.pairwise(bending)
        )
        and bending[-1]["relative_error"] < 0.005,
        "central_difference": gradients["fd_relative"] < 1.0e-6,
    }
    if with_jax:
        flags["jax_sparse"] = (
            max(
                multi["implicit_relative"],
                multi["implicit_value_error"],
                multi["implicit_residual"],
                gradients["implicit_relative"],
                gradients["implicit_value_error"],
            )
            < 1.0e-8
        )
        flags["jax"] = (
            max(gradients["jax_relative"], gradients["jax_value_error"]) < 1.0e-8
        )
    return {
        "multi": multi,
        "thermal": heat,
        "flow": flow,
        "expansion": expansion,
        "beam": beam,
        "bending": bending,
        "gradients": gradients,
        "checks": flags,
        "passed": all(flags.values()),
    }
