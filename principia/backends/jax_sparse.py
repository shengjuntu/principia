"""Implicit differentiation of block sparse equilibrium via JAX.

The JAX operator is an element scatter-add. A SciPy callback solves the
primal and transpose systems. Only symmetric constrained matrices are used.
"""

import numpy as np

from .scipy_sparse import assemble, recover_many, solve_free


def build_implicit(d, forces, weights, recovery=recover_many):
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
    s = d.system
    H = d.H.tocoo()

    def host_solve(scale, rhs):
        K = assemble(s, np.asarray(scale))
        return solve_free(s, K, np.asarray(rhs))

    def loss(x, conn, free, ke, rows, cols, data, rhs, weights):
        # Sparse density filtering, with its transpose produced by AD.
        rho = jnp.zeros_like(x).at[rows].add(data * x[cols])
        scale = d.floor + (1.0 - d.floor) * rho**d.power
        shape = (len(s.force), rhs.shape[1])

        def matvec(v):
            u = jnp.zeros(shape, dtype=x.dtype).at[free].set(v)
            edge = (ke @ u[conn]) * scale[:, None, None]
            return jnp.zeros_like(u).at[conn].add(edge)[free]

        def linear_solve(_, b):
            return jax.pure_callback(
                host_solve, jax.ShapeDtypeStruct(b.shape, b.dtype), scale, b
            )

        u = jax.lax.custom_linear_solve(matvec, rhs, solve=linear_solve, symmetric=True)
        return jnp.sum((rhs * u) * weights[None, :]), u

    with x64():
        args = tuple(
            jnp.asarray(v)
            for v in (
                s.grid.dofs,
                s.free,
                s.ke,
                H.row,
                H.col,
                H.data,
                forces[s.free],
                weights,
            )
        )
        differentiated = jax.jit(jax.value_and_grad(loss, has_aux=True))

    def evaluate(x):
        scale = d.scale(d.physical(x))
        with x64():
            (value, displacements), grad = differentiated(
                jnp.asarray(x, dtype=jnp.float64), *args
            )
            u = np.zeros_like(forces)
            u[s.free] = np.asarray(displacements)
            grad = np.asarray(grad)
        states = recovery(s, assemble(s, scale), scale, forces, u)
        expected = weights @ np.array([a.compliance for a in states])
        if (
            not np.isclose(float(value), expected, rtol=1.0e-8, atol=0.0)
            or not np.isfinite(grad).all()
        ):
            raise ArithmeticError("invalid sparse derivative or inconsistent objective")
        return states, grad

    return evaluate
