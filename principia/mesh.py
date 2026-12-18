"""Structured, active-cell Q4 grids. Coordinates increase rightwards and upwards."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    xy: np.ndarray
    cells: np.ndarray
    dofs: np.ndarray
    active: np.ndarray
    centers: np.ndarray


def structured_grid(
    nx: int, ny: int, width: float, height: float, bracket=False
) -> Grid:
    # Each row starts on the left. Cell 0 starts at the lower left.
    x, y = np.meshgrid(np.linspace(0, width, nx + 1), np.linspace(0, height, ny + 1))
    idx = np.arange(x.size).reshape(x.shape)
    base = idx[:-1, :-1].ravel()
    active = np.ones((ny, nx), bool)
    if bracket:
        # Keep lower and left legs. Exclude all orphan DOFs in the cut-out.
        active[round(0.4 * ny) :, round(0.4 * nx) :] = False
    base = base[active.ravel()]
    ids = base[:, None] + np.array([0, 1, nx + 2, nx + 1])
    keep, cells = np.unique(ids, return_inverse=True)
    cells = cells.reshape(-1, 4)
    xy = np.column_stack([x.ravel()[keep], y.ravel()[keep]])
    dofs = (2 * cells[:, :, None] + np.array([0, 1])).reshape(-1, 8)
    return Grid(xy, cells, dofs, active, xy[cells].mean(axis=1))
