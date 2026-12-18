"""Directional compliance of a fixed design under an in-plane resultant."""

import numpy as np

from ..backends.scipy_sparse import solve_many
from .loads import directions, load_basis


def directional_compliance(matrix, angles):
    v = directions(angles)
    return np.einsum("i...,ij,j...->...", v, np.asarray(matrix), v)


def survey(s, scale):
    """F contains the two basis loads, both with the specified total magnitude."""
    F = load_basis(s)
    states = solve_many(s, scale, F)
    matrix = F.T @ np.column_stack([a.displacement for a in states])
    reciprocity = float(
        np.linalg.norm(matrix - matrix.T) / max(np.linalg.norm(matrix), 1.0e-30)
    )
    matrix = (matrix + matrix.T) * 0.5
    values, vectors = np.linalg.eigh(matrix)
    residual = max(a.residual for a in states)
    if values[0] <= 0 or reciprocity > 1.0e-6 or residual > 1.0e-6:
        raise ArithmeticError("invalid directional stiffness or force balance")
    angle = float(np.rad2deg(np.arctan2(vectors[1, -1], vectors[0, -1])))
    return {
        "matrix_Nmm": matrix.tolist(),
        "reciprocity_error": reciprocity,
        "basis_residual": residual,
        "worst_angle_deg": (angle + 90) % 180 - 90,
        "worst_compliance": float(values[-1]),
        "best_compliance": float(values[0]),
    }
