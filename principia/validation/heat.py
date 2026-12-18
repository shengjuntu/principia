"""Verification with an analytic slab, a power balance and derivative checks."""

import numpy as np

from ..differentiation.thermal import (
    joint_evaluator,
    make_heat_evaluator,
    thermal_design,
)
from ..optimization.design import create_design
from ..physics.elasticity import Model, prepare
from ..physics.loads import LoadCase
from ..physics.thermal import Thermal, prepare_heat, solve_heat


def verify_heat(with_jax=False):
    m = Model(width=120.0, height=60.0, nx=20, ny=8, thickness=4.0)
    sys = prepare_heat(prepare(m), Thermal())
    state = solve_heat(sys)
    delta = (
        sys.spec.power_w
        * m.width
        * 1000
        / (sys.spec.conductivity * m.height * m.thickness)
    )
    exact = sys.grid.xy[:, 0] * delta / m.width
    slab = {
        "analytic_end_c": sys.spec.sink_c + delta,
        "computed_end_c": sys.spec.sink_c + state.compliance / sys.spec.power_w,
        "max_temperature_error_K": float(np.max(abs(state.rise - exact))),
        "balance_error": state.balance,
        "residual": state.residual,
        "work_error": state.work_error,
    }
    s = prepare(Model(width=48.0, height=24.0, nx=10, ny=5, loading="patch"))
    d = create_design(s)
    hd = thermal_design(d, prepare_heat(s, Thermal(source_width=7.0, penalty=2.4)))
    cases = (LoadCase(0, 2.0), LoadCase(48.0))
    x = np.linspace(0.28, 0.78, s.size)

    def engine(which, method):
        if which == "joint":
            return joint_evaluator(d, hd, method, cases, 0.6)[0]
        return make_heat_evaluator(hd, method)

    out = {"slab": slab}
    checks = {
        "thermal_slab": max(
            slab["max_temperature_error_K"],
            slab["balance_error"],
            slab["work_error"],
            slab["residual"],
        )
        < 1.0e-8
    }
    for which in ("heat", "joint"):
        fn = engine(which, "analytical")
        val, g = fn(x)
        h = 1.0e-5
        fd = np.array(
            [
                (fn(x + z)[0].compliance - fn(x - z)[0].compliance) / (2 * h)
                for z in np.eye(len(x)) * h
            ]
        )
        errors = {
            "central_difference": float(np.linalg.norm(fd - g) / np.linalg.norm(g))
        }
        checks[which + "_gradient"] = errors["central_difference"] < 1.0e-6
        if with_jax:
            for method in ("jax", "jax-sparse"):
                v, ad = engine(which, method)(x)
                errors[method] = float(np.linalg.norm(ad - g) / np.linalg.norm(g))
                errors[method + "_value"] = abs(v.compliance / val.compliance - 1.0)
            checks[which + "_ad"] = (
                max(v for k, v in errors.items() if k.startswith("jax")) < 1.0e-8
            )
        out[which] = errors
    return out, checks
