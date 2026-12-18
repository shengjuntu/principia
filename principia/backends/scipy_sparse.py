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


def solve(s: System, modulus=None) -> Solution:
    scale = np.ones(s.size) if modulus is None else np.asarray(modulus, dtype=float)
    if scale.shape != (s.size,) or np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("expected one positive finite modulus ratio per element")
    K = assemble(s, scale)
    u = np.zeros_like(s.force)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        try:
            u[s.free] = spsolve(K[s.free, :][:, s.free], s.force[s.free])
        except MatrixRankWarning as exc:
            raise ArithmeticError("singular stiffness matrix") from exc
    if not np.isfinite(u).all():
        raise ArithmeticError("non-finite displacement")
    balance = K @ u - s.force
    residual = np.linalg.norm(balance[s.free]) / max(np.linalg.norm(s.force), 1e-30)
    balance[s.free] = 0.0
    local = u[s.grid.dofs]
    work = np.einsum("ij,ij->i", local @ s.ke, local)
    stress = (local @ s.center_stress.T) * scale[:, None]
    return Solution(
        u,
        balance,
        float(u @ s.force),
        float(0.5 * scale @ work),
        float(residual),
        work,
        stress,
    )
