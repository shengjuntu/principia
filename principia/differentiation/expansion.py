"""Coupled density derivative of the signed vertical probe displacement in mm."""

import numpy as np

from ..backends.scipy_sparse import assemble, solve_free
from ..physics.expansion import coupling, element_coupling, probe
from ..physics.thermal import solve_heat
from .thermal import thermal_design


def _solve(s, K, b):
    v = np.zeros_like(b)
    v[s.free] = solve_free(s, K, b[s.free])
    return v


def drift_adjoint(d, heat, alpha, x):
    """Two forward and two adjoint solves. Heat and mechanics share one H."""
    s = d.system
    if s.model != heat.model:
        raise ValueError("the two fields need the same model")
    hd = thermal_design(d, heat)
    rho = d.physical(x)
    a = d.scale(rho)
    k = hd.scale(rho)
    t = solve_heat(heat, k).rise
    K = assemble(s, a)
    G = coupling(s, alpha, a)
    u = _solve(s, K, s.force + G @ t)
    c = probe(s)[1]
    lam = _solve(s, K, c)
    mu = _solve(heat, assemble(heat, k), G.T @ lam)
    # lambda.T (G' theta - K' u) - mu.T K_T' theta, followed by H.T.
    nodes, dofs = s.grid.cells, s.grid.dofs
    dm = t[nodes] @ element_coupling(s.model, alpha).T - u[dofs] @ s.ke.T
    dt = t[nodes] @ heat.ke.T

    def slope(obj):
        return (1 - obj.floor) * obj.power * rho ** (obj.power - 1)

    g = slope(d) * np.sum(lam[dofs] * dm, axis=1) - slope(hd) * np.sum(
        mu[nodes] * dt, axis=1
    )
    return float(c @ u), d.H.T @ g


def drift_dense_ad(d, heat, alpha, x):
    """Small-system JAX reference for the entire conduction -> elasticity chain."""
    s = d.system
    if s.model != heat.model or len(s.force) > 1200:
        raise ValueError("matching models and at most 1200 mechanical DOF required")
    d.physical(x)
    hd = thermal_design(d, heat)
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise RuntimeError(
            'install the optional ad extra: pip install ".[ad]"'
        ) from exc
    if hasattr(jax, "enable_x64"):
        x64 = jax.enable_x64
    else:
        from jax.experimental import enable_x64 as x64

    def matrix(a, b, block, scale):
        vals = scale[:, None, None] * jnp.asarray(block)
        out = jnp.zeros((len(a.force), len(b.force)))
        return out.at[a.grid.dofs[:, :, None], b.grid.dofs[:, None, :]].add(vals)

    def field(obj, K, rhs):
        free = obj.free
        y = jnp.linalg.solve(K[free[:, None], free[None, :]], rhs[free])
        return jnp.zeros_like(rhs).at[free].set(y)

    def loss(z):
        rho = jnp.asarray(d.H.toarray()) @ z
        t = field(
            heat, matrix(heat, heat, heat.ke, hd.scale(rho)), jnp.asarray(heat.force)
        )
        G = matrix(s, heat, element_coupling(s.model, alpha), d.scale(rho))
        u = field(s, matrix(s, s, s.ke, d.scale(rho)), jnp.asarray(s.force) + G @ t)
        return jnp.asarray(probe(s)[1]) @ u

    with x64():
        val, grad = jax.value_and_grad(loss)(jnp.asarray(x, dtype=jnp.float64))
    return float(val), np.asarray(grad)
