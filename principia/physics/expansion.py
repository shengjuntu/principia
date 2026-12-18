"""One-way small-strain plane stress with prescribed nodal temperature change.

The stress-free reference is the isothermal assembly at the sink temperature.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix

from ..backends.scipy_sparse import assemble, solve_free, validated_scale
from .elasticity import check_number, plane_stress, strain_matrix


def quadrature(model):
    dx, dy = model.width / model.nx, model.height / model.ny
    pts = (-1 / np.sqrt(3), 1 / np.sqrt(3))
    for xi in pts:
        for eta in pts:
            n = (
                (1 + np.array([-1, 1, 1, -1]) * xi)
                * (1 + np.array([-1, -1, 1, 1]) * eta)
                / 4
            )
            yield n, strain_matrix(dx, dy, xi, eta), dx * dy * model.thickness / 4


def element_coupling(model, alpha):
    """8 x 4 matrix multiplying the four nodal temperature changes (K)."""
    check_number(alpha, "expansion_per_k")
    D = plane_stress(model.young, model.nu)
    stress = D @ np.array([alpha, alpha, 0.0])
    return sum(np.outer(B.T @ stress, n) * v for n, B, v in quadrature(model))


def coupling(s, alpha, modulus=None):
    """Assemble the thermal load operator G at a fixed physical density."""
    scale = validated_scale(s, modulus)
    values = scale[:, None] * element_coupling(s.model, alpha).ravel()
    rows = s.grid.dofs.repeat(4, axis=1)
    cols = np.tile(s.grid.cells, (1, 8))
    return coo_matrix(
        (values.ravel(), (rows.ravel(), cols.ravel())),
        shape=(len(s.force), len(s.grid.xy)),
    ).tocsr()


@dataclass(frozen=True)
class Expanded:
    displacement: np.ndarray
    thermal_force: np.ndarray
    reactions: np.ndarray
    stress: np.ndarray
    strain_energy: float
    residual: float
    force_error: float
    moment_error: float

    @property
    def mises(self):
        sx, sy, t = self.stress.T
        return np.sqrt(sx * sx - sx * sy + sy * sy + 3 * t * t)


def solve_expanded(s, rise, alpha, modulus=None):
    """Solve actual equilibrium and recover elastic stress, excluding free strain."""
    scale = validated_scale(s, modulus)
    t = np.asarray(rise, float)
    if t.shape != (len(s.grid.xy),) or not np.isfinite(t).all():
        raise ValueError("one finite temperature change per node is required")
    G = coupling(s, alpha, scale)
    h = G @ t
    K = assemble(s, scale)
    rhs = s.force + h
    u = np.zeros_like(rhs)
    u[s.free] = solve_free(s, K, rhs[s.free])
    r = K @ u - rhs
    norm = max(np.linalg.norm(s.force), np.linalg.norm(h), 1e-30)
    residual = float(np.linalg.norm(r[s.free]) / norm)
    r[s.free] = 0.0
    # G t represents internal initial strain, so it is absent from external balance.
    ext = (s.force + r).reshape(-1, 2)
    x, y = s.grid.xy.T
    force_error = float(np.linalg.norm(ext.sum(axis=0)) / norm)
    moment_error = float(
        abs(x @ ext[:, 1] - y @ ext[:, 0]) / (norm * max(s.model.width, s.model.height))
    )
    m = s.model
    D = plane_stress(m.young, m.nu)
    ue = u[s.grid.dofs]
    theta = t[s.grid.cells]
    a = np.array([alpha, alpha, 0.0])
    stress = (ue @ s.center_stress.T - np.outer(theta.mean(axis=1), D @ a)) * scale[
        :, None
    ]
    # Integrate elastic energy using the same Gauss points as the stiffness.
    energy = 0.0
    for n, B, dv in quadrature(m):
        e = ue @ B.T - np.outer(theta @ n, a)
        energy += 0.5 * dv * (scale @ np.einsum("ij,ij->i", e @ D, e))
    if (
        not np.isfinite([residual, force_error, moment_error, energy]).all()
        or max(residual, force_error, moment_error) > 1e-6
        or not np.isfinite(stress).all()
    ):
        raise ArithmeticError("invalid thermoelastic response or support balance")
    return Expanded(u, h, r, stress, float(energy), residual, force_error, moment_error)


def probe(s):
    """A two-row observation operator for the original downward load patch."""
    weights = -s.force[1::2] / s.model.load
    return np.kron(weights[None, :], np.eye(2))
