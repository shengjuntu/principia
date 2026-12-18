"""Optional, small-system AD reference and alternative OC gradient."""

import numpy as np


def build_autodiff(d, forces=None, weights=None):
    s = d.system
    if len(s.force) > 1200:
        raise ValueError("JAX reference limited to 1200 DOF")
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise RuntimeError(
            'install the optional ad extra: pip install ".[ad]"'
        ) from exc
    # Keep double precision local to this reference solve.
    if hasattr(jax, "enable_x64"):
        precision = jax.enable_x64
    else:
        from jax.experimental import enable_x64

        precision = enable_x64
    with precision():
        H = jnp.asarray(d.H.toarray())
        conn = jnp.asarray(s.grid.dofs)
        ff = jnp.asarray(s.free)
        force = jnp.asarray(s.force[:, None] if forces is None else forces)[ff]
        w = jnp.asarray([1.0] if weights is None else weights)

        # Independent dense scatter-add (no SciPy sparse matrix or analytical gradient).
        def energy(z):
            rho = H @ z
            scale = d.floor + (1.0 - d.floor) * rho**d.power
            blocks = scale[:, None, None] * jnp.asarray(s.ke)
            global_k = jnp.zeros((s.force.size, s.force.size), dtype=z.dtype)
            global_k = global_k.at[conn[:, :, None], conn[:, None, :]].add(blocks)
            u = jnp.linalg.solve(global_k[ff[:, None], ff[None, :]], force)
            return jnp.sum((force * u) * w[None, :])

        differentiate = jax.value_and_grad(energy)

    def evaluate(x):
        d.physical(x)
        with precision():
            value, grad = differentiate(jnp.asarray(x, dtype=jnp.float64))
            return float(value), np.asarray(grad)

    return evaluate


def autodiff(d, x):
    return build_autodiff(d)(x)
