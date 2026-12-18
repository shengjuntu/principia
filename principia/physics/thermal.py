"""Q4 conduction of a thin plate. Internal lengths in mm and power in W."""

from dataclasses import dataclass, replace

import numpy as np

from ..backends.scipy_sparse import assemble, solve_free, validated_scale
from ..mesh import Grid
from .elasticity import Model, check_number, distributed_patch, strain_matrix


@dataclass(frozen=True)
class Thermal:
    conductivity: float = 200.0
    power_w: float = 6.0
    sink_c: float = 25.0
    source_width: float | None = None
    penalty: float = 3.0
    floor: float = 0.0002

    def __post_init__(self):
        for key in (
            "conductivity",
            "power_w",
            "sink_c",
            "penalty",
            "floor",
            "source_width",
        ):
            value = getattr(self, key)
            if value is None and key == "source_width":
                continue
            check_number(value, key)
            if key != "sink_c" and value <= 0:
                raise ValueError(f"{key} must be positive")
        if self.penalty < 1 or self.floor >= 1:
            raise ValueError("invalid thermal interpolation parameters")
        if self.sink_c < -273.15:
            raise ValueError("sink below absolute zero")


@dataclass(frozen=True)
class HeatSystem:
    model: Model
    spec: Thermal
    grid: Grid
    ke: np.ndarray
    grad: np.ndarray
    free: np.ndarray
    fixed: np.ndarray
    force: np.ndarray
    rows: np.ndarray
    cols: np.ndarray

    @property
    def size(self):
        return len(self.grid.cells)


@dataclass(frozen=True)
class Temperature:
    rise: np.ndarray
    extracted: np.ndarray
    flux: np.ndarray
    compliance: float
    solid_element_work: np.ndarray
    residual: float
    balance: float
    work_error: float


def gradient(dx, dy, xi=0.0, eta=0.0):
    b = strain_matrix(dx, dy, xi, eta)
    return np.vstack((b[0, ::2], b[1, 1::2]))


def element(dx, dy, thickness, conductivity):
    k = np.zeros((4, 4))
    points = [-1 / np.sqrt(3), 1 / np.sqrt(3)]
    for xi in points:
        for eta in points:
            g = gradient(dx, dy, xi, eta)
            k += g.T @ g
    return k * thickness * (conductivity / 1000) * dx * dy / 4


def prepare_heat(s, spec, *, offset=0.0):
    """The mechanical mesh supplies geometry and the clamped isothermal edge."""
    m = s.model
    grid = replace(s.grid, dofs=s.grid.cells)
    x, y = grid.xy.T
    fixed = s.fixed[::2] // 2
    edge = np.flatnonzero(x == m.width)
    span = y[edge[-1]] - y[edge[0]]
    width = spec.source_width if spec.source_width is not None else span
    heat = np.zeros(len(x))
    heat[edge] = spec.power_w * distributed_patch(y[edge], width, offset)
    free = np.setdiff1d(np.arange(len(x)), fixed)
    dx, dy = m.width / m.nx, m.height / m.ny
    return HeatSystem(
        m,
        spec,
        grid,
        element(dx, dy, m.thickness, spec.conductivity),
        gradient(dx, dy),
        free,
        fixed,
        heat,
        grid.cells.repeat(4, axis=1).ravel(),
        np.tile(grid.cells, (1, 4)).ravel(),
    )


def recover_heat(s, K, scale, forces, u):
    """Return one thermal state using the same recovery interface as block elasticity."""
    if u.shape != (len(s.force), 1):
        raise ValueError("one thermal load column expected")
    t = u[:, 0]
    q = forces[:, 0]
    r = K @ t - q
    residual = float(np.linalg.norm(r[s.free]) / np.linalg.norm(q))
    removed = np.zeros_like(t)
    removed[s.fixed] = -r[s.fixed]
    balance = float(abs(removed.sum() / q.sum() - 1))
    local = t[s.grid.cells]
    work = np.einsum("ij,ij->i", local @ s.ke, local)
    # K/mm to K/m for flux density in W/m^2.
    flux = -(local @ s.grad.T) * (s.spec.conductivity * 1000 * scale[:, None])
    c = float(t @ q)
    error = float(abs(scale @ work / c - 1)) if c > 0 else np.inf
    if (
        not np.isfinite([residual, balance, error]).all()
        or max(residual, balance, error) > 1.0e-6
    ):
        raise ArithmeticError("invalid heat balance, energy or free residual")
    return (Temperature(t, removed, flux, c, work, residual, balance, error),)


def solve_heat(s, modulus=None):
    scale = validated_scale(s, modulus)
    K = assemble(s, scale)
    u = np.zeros_like(s.force)
    u[s.free] = solve_free(s, K, s.force[s.free])
    return recover_heat(s, K, scale, s.force[:, None], u[:, None])[0]


def heat_metrics(s, state):
    return {
        "thermal_compliance_WK": state.compliance,
        "source_c": s.spec.sink_c + state.compliance / s.spec.power_w,
        "peak_c": s.spec.sink_c + float(state.rise.max()),
        "resistance_K_W": state.compliance / s.spec.power_w**2,
        "extracted_W": float(state.extracted.sum()),
        "heat_balance_error": state.balance,
        "thermal_work_error": state.work_error,
        "thermal_residual": state.residual,
    }
