"""Small-strain isotropic elasticity. Units: mm, N and MPa."""

from dataclasses import asdict, dataclass

import numpy as np

from ..mesh import Grid, structured_grid


def check_number(x, label):
    if type(x) not in (int, float) or not np.isfinite(x):
        raise ValueError(f"{label} must be a finite number")


@dataclass(frozen=True)
class Model:
    nx: int = 80
    ny: int = 8
    width: float = 240.0
    height: float = 24.0
    thickness: float = 4.0
    young: float = 70000.0
    nu: float = 0.30
    load: float = 20.0
    shape: str = "beam"
    loading: str = "edge"
    patch_width: float | None = None

    def __post_init__(self):
        if self.shape not in ("beam", "bracket") or self.loading not in (
            "edge",
            "patch",
        ):
            raise ValueError("shape: beam or bracket; loading: edge or patch")
        if self.patch_width is not None and self.loading != "patch":
            raise ValueError("patch_width requires patch loading")
        for k, v in asdict(self).items():
            if k == "patch_width" and v is None:
                continue
            if k in ("shape", "loading"):
                continue
            check_number(v, k)
            if k in ("nx", "ny") and (type(v) is not int or v < 2):
                raise ValueError(f"{k} must be an integer >= 2")
            valid = (-1 < v < 0.5) if k == "nu" else (v > 0)
            if not valid:
                raise ValueError(f"invalid {k}")
        if self.shape == "bracket" and min(self.nx, self.ny) < 5:
            raise ValueError("bracket needs at least 5 cells along each axis")


def plane_stress(E, nu):
    """Voigt order: xx, yy, xy. The last strain component is engineering shear."""
    return (
        E / (1 - nu**2) * np.array([[1.0, nu, 0], [nu, 1.0, 0], [0, 0, (1 - nu) * 0.5]])
    )


def strain_matrix(dx, dy, xi=0.0, eta=0.0):
    """Reference square [-1,1]^2 mapped to an axis-aligned rectangle."""
    i = np.array([-1.0, 1.0, 1.0, -1.0])
    j = np.array([-1.0, -1.0, 1.0, 1.0])
    gx = i * (1 + j * eta) / (2 * dx)
    gy = j * (1 + i * xi) / (2 * dy)
    B = np.zeros((3, 8))
    B[0, ::2] = gx
    B[1, 1::2] = gy
    B[2, ::2] = gy
    B[2, 1::2] = gx
    return B


def stiffness(dx, dy, t, D):
    """Full 2 by 2 Gauss integration, unit weights."""
    K = np.zeros((8, 8))
    pts = (-1 / np.sqrt(3), 1 / np.sqrt(3))
    for xi in pts:
        for eta in pts:
            B = strain_matrix(dx, dy, xi, eta)
            K += B.T @ D @ B * (t * dx * dy / 4.0)
    return (K + K.T) * 0.5


@dataclass(frozen=True)
class System:
    model: Model
    grid: Grid
    ke: np.ndarray
    center_stress: np.ndarray
    free: np.ndarray
    fixed: np.ndarray
    force: np.ndarray
    rows: np.ndarray
    cols: np.ndarray

    @property
    def size(self):
        return len(self.grid.cells)


def distributed_patch(y, width, offset=0.0):
    """Integrate edge shape functions over an offset interval, even within an edge."""
    extent = y[-1] - y[0]
    if (
        not np.isfinite([offset, width]).all()
        or width <= 0
        or width + 2 * abs(offset) > extent * (1.0 + 1e-12)
    ):
        raise ValueError("patch_width exceeds the loaded edge")
    a, b = (y[0] + y[-1] - width) / 2 + offset, (y[0] + y[-1] + width) / 2 + offset
    start = np.maximum(y[:-1], a)
    end = np.minimum(y[1:], b)
    span = np.maximum(end - start, 0.0)
    # Each linear shape function integrates exactly at the clipped midpoint.
    t = ((start + end) / 2 - y[:-1]) / np.diff(y)
    w = np.zeros_like(y, dtype=float)
    w[:-1] += span * (1.0 - t)
    w[1:] += span * t
    if w.sum() <= 0:
        raise ValueError("load patch is too narrow for this geometry")
    return w / w.sum()


def prepare(m: Model) -> System:
    mesh = structured_grid(m.nx, m.ny, m.width, m.height, m.shape == "bracket")
    x, y = mesh.xy.T
    clamped = np.flatnonzero(x == 0 if m.shape == "beam" else y == m.height)
    fixed = (2 * clamped[:, None] + np.array([0, 1])).ravel()
    edge = np.flatnonzero(x == m.width)
    if m.patch_width is not None:
        w = distributed_patch(y[edge], m.patch_width)
    else:
        # Keep v0.1's two-edge patch when no physical width is specified.
        if m.loading == "patch":
            mid = len(edge) // 2
            edge = edge[mid - 1 : mid + 2]
        w = np.ones(len(edge))
        w[[0, -1]] = 0.5
    force = np.zeros(2 * len(x))
    force[2 * edge + 1] = -m.load * w / w.sum()
    free = np.setdiff1d(np.arange(len(force)), fixed)
    dx, dy = m.width / m.nx, m.height / m.ny
    D = plane_stress(m.young, m.nu)
    rows = mesh.dofs.repeat(8, axis=1).ravel()
    cols = np.tile(mesh.dofs, (1, 8)).ravel()
    return System(
        m,
        mesh,
        stiffness(dx, dy, m.thickness, D),
        D @ strain_matrix(dx, dy),
        free,
        fixed,
        force,
        rows,
        cols,
    )


def beam_tip(m: Model):
    """Euler-Bernoulli reference, positive downward magnitude, uniform solid beam."""
    if m.shape != "beam" or m.loading != "edge":
        raise ValueError("reference only applies to the solid end-loaded beam")
    inertia = m.thickness * m.height**3 / 12
    return m.load * m.width**3 / (3 * m.young * inertia)
