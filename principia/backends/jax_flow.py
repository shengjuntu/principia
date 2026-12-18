"""Direct dense AD and sparse implicit AD for the MAC saddle-point problem."""

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def build_flow_ad(d, method, system):
    if method not in ("jax", "jax-sparse"):
        raise ValueError("unsupported flow derivative")
    base, rhs = system
    if method == "jax" and len(rhs) > 1200:
        raise ValueError("dense JAX flow reference limited to 1200 unknowns")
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

    def encode(M):
        if method == "jax":
            return jnp.asarray(M.toarray())
        A = M.tocoo()
        return tuple(jnp.asarray(v) for v in (A.row, A.col, A.data))

    def mul(A, x, n):
        if method == "jax":
            return A @ x
        r, c, val = A
        return jnp.zeros(n, dtype=x.dtype).at[r].add(val * x[c])

    def functional(x, z, lam, H, W, L, K, g, b, free):
        rho = mul(H, x, s.size)
        drag = mul(W, s.drag(rho), len(g))
        diag = jnp.zeros_like(b).at[: len(free)].set(drag[free])
        if method == "jax":
            z = jnp.linalg.solve(K + jnp.diag(diag), b)
        u = g.at[free].set(z[: len(free)])
        loss = u @ (mul(L, u, len(g)) + drag * u)
        if method == "jax":
            return loss
        residual = mul(K, z, len(b)) + diag * z - b
        return loss - lam @ residual

    with x64():
        args = (
            *(encode(M) for M in (d.H, s.weights, s.lap, base)),
            jnp.asarray(s.boundary),
            jnp.asarray(rhs),
            jnp.asarray(s.free),
        )
        value_grad = jax.jit(jax.value_and_grad(functional))
        if method == "jax-sparse":
            state_grad = jax.jit(jax.grad(functional, argnums=1))

    def evaluate(x):
        with x64():
            xx = jnp.asarray(x, dtype=jnp.float64)
            z = lam = None
            if method == "jax-sparse":
                # Solve primal and transpose on the CPU. JAX differentiates the
                # loss and full residual, with no global precision or callback state.
                drag = s.weights @ s.drag(d.physical(x))
                A = base + diags(np.r_[drag[s.free], np.zeros(s.size - 1)])
                z = jnp.asarray(spsolve(A, rhs))
                dv = np.asarray(state_grad(xx, z, jnp.zeros_like(z), *args))
                lam = jnp.asarray(spsolve(A.T.tocsr(), dv))
            v, g = value_grad(xx, z, lam, *args)
            return float(v), np.asarray(g)

    return evaluate
