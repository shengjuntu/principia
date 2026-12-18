"""Sparse forward solve. Densities are converted to modulus ratios upstream."""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from ..physics.elasticity import System


@dataclass(frozen=True)
class Solution:
    displacement: np.ndarray
    reactions: np.ndarray
    compliance: float
    strain_energy: float
    residual: float
    solid_element_work: np.ndarray
    stress: np.ndarray

    @property
    def mises(self):
        sx, sy, t = self.stress.T
        return np.sqrt(sx * sx - sx * sy + sy * sy + 3 * t * t)


def assemble(s: System, modulus):
    n = len(s.force)
    vals = (np.asarray(modulus)[:, None] * s.ke.ravel()).ravel()
    return coo_matrix((vals, (s.rows, s.cols)), shape=(n, n)).tocsr()


def validated_scale(s, modulus):
    scale = np.ones(s.size) if modulus is None else np.asarray(modulus, dtype=float)
    if scale.shape != (s.size,) or np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("expected one positive finite modulus ratio per element")
    return scale


def solve_free(s, K, rhs):
    """One sparse factorization for the complete block of load columns."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        try:
            u = spsolve(K[s.free, :][:, s.free], rhs)
        except MatrixRankWarning as exc:
            raise ArithmeticError("singular stiffness matrix") from exc
    u = np.asarray(u).reshape(rhs.shape)
    if not np.isfinite(u).all():
        raise ArithmeticError("non-finite displacement")
    return u


def solve_many(s, modulus, forces):
    scale = validated_scale(s, modulus)
    forces = np.asarray(forces, dtype=float)
    if (
        forces.ndim != 2
        or len(forces) != len(s.force)
        or forces.shape[1] == 0
        or not np.isfinite(forces).all()
    ):
        raise ValueError("expected a finite DOF by load case matrix")
    K = assemble(s, scale)
    u = np.zeros_like(forces)
    u[s.free] = solve_free(s, K, forces[s.free])
    return recover_many(s, K, scale, forces, u)


def recover_many(s, K, scale, forces, u):
    balance = K @ u - forces
    return tuple(
        recover(s, scale, forces[:, j], u[:, j], balance[:, j])
        for j in range(forces.shape[1])
    )


def solve(s: System, modulus=None) -> Solution:
    return solve_many(s, modulus, s.force[:, None])[0]


def recover(s, scale, force, u, balance):
    residual = np.linalg.norm(balance[s.free]) / max(np.linalg.norm(force), 1e-30)
    balance[s.free] = 0.0
    local = u[s.grid.dofs]
    work = np.einsum("ij,ij->i", local @ s.ke, local)
    stress = (local @ s.center_stress.T) * scale[:, None]
    return Solution(
        u,
        balance,
        float(u @ force),
        float(0.5 * scale @ work),
        float(residual),
        work,
        stress,
    )
