"""SIMP design map and row-normalized neighborhood averaging."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from ..physics.elasticity import System, check_number


@dataclass(frozen=True)
class Design:
    system: System
    H: csr_matrix
    power: float
    floor: float

    def physical(self, x):
        x = np.asarray(x, float)
        if x.shape != (self.system.size,) or not np.all((0 <= x) & (x <= 1)):
            raise ValueError("one design variable in [0,1] per active cell is required")
        return self.H @ x

    def scale(self, rho):
        return self.floor + (1 - self.floor) * rho**self.power

    @property
    def volume_gradient(self):
        return np.asarray(self.H.sum(axis=0)).ravel() / self.system.size


def create_design(s: System, radius=1.6, power=3.0, floor=1e-6):
    """Radius in units of min(dx,dy). Distances use physical cell centers."""
    for k, v in [("radius", radius), ("power", power), ("floor", floor)]:
        check_number(v, k)
    if radius <= 0 or power < 1 or not 0 < floor < 1:
        raise ValueError("invalid SIMP parameters")
    m = s.model
    length = radius * min(m.width / m.nx, m.height / m.ny)
    H = density_filter(s.grid.centers, length)
    return Design(s, H, power, floor)


def density_filter(centers, length):
    """Row-normalized conical averaging over physical or scaled cell centers."""
    tree = cKDTree(centers)
    dist = tree.sparse_distance_matrix(tree, length, output_type="coo_matrix")
    H = csr_matrix(
        (np.maximum(length - dist.data, 0), (dist.row, dist.col)), shape=dist.shape
    )
    H.eliminate_zeros()
    H.data /= np.repeat(np.asarray(H.sum(axis=1)).ravel(), np.diff(H.indptr))
    return H
