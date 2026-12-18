"""Steady incompressible Stokes-Brinkman flow on a rectangular MAC grid.

Lengths, speed and pressure are scaled by H, Q/(b H), and mu Q/(b H^2).
All port velocities are prescribed. One pressure cell fixes the gauge.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import bmat, coo_matrix, diags
from scipy.sparse.linalg import spsolve

from .elasticity import check_number


@dataclass(frozen=True)
class Channel:
    nx: int = 48
    ny: int = 24
    width_mm: float = 2.0
    height_mm: float = 1.0
    span_mm: float = 1.0
    viscosity_pa_s: float = 0.1
    flow_ul_s: float = 1.0
    ports: str = "double"
    resistance: float = 25000.0
    interpolation: float = 0.1

    def __post_init__(self):
        for name in ("nx", "ny"):
            n = getattr(self, name)
            if type(n) is not int or n < 3:
                raise ValueError("nx and ny must be integers >= 3")
        for name in (
            "width_mm",
            "height_mm",
            "span_mm",
            "viscosity_pa_s",
            "flow_ul_s",
            "resistance",
            "interpolation",
        ):
            value = getattr(self, name)
            check_number(value, name)
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.ports not in ("full", "double", "offset"):
            raise ValueError("choose full, double or offset ports")
        if self.ports != "full" and self.ny < 12:
            raise ValueError("port profiles need at least 12 cells across the height")

    @property
    def speed(self):
        return self.flow_ul_s * 1.0e-3 / (self.height_mm * self.span_mm)

    @property
    def pressure(self):
        return self.viscosity_pa_s * self.speed / (self.height_mm * 0.001)

    @property
    def power(self):
        return self.pressure * self.flow_ul_s  # Pa times microliters/s equals nanowatts


def profile(n, ports, side):
    """Exact face averages of prescribed parabolas with unit total flux."""
    windows = {
        "full": [(0.0, 1.0)],
        "double": [(1 / 6, 1 / 3), (2 / 3, 5 / 6)],
        "offset": [(1 / 8, 3 / 8)] if side == 0 else [(5 / 8, 7 / 8)],
    }[ports]
    y = np.linspace(0.0, 1.0, n + 1)
    f = np.zeros(n + 1)
    for low, high in windows:
        t = np.clip((y - low) / (high - low), 0.0, 1.0)
        f += t * t * (3.0 - 2.0 * t)
    return n * np.diff(f) / len(windows)


@dataclass(frozen=True)
class FlowGrid:
    model: Channel
    u: np.ndarray
    v: np.ndarray
    boundary: np.ndarray
    free: np.ndarray
    lap: object
    div: object
    weights: object
    dx: float
    dy: float

    @property
    def size(self):
        return self.model.nx * self.model.ny

    def drag(self, rho):
        q = self.model.interpolation
        return self.model.resistance * q * (1 - rho) / (rho + q)

    def derivative(self, rho):
        q = self.model.interpolation
        return -self.model.resistance * q * (1 + q) / (rho + q) ** 2


def prepare_flow(m):
    nx, ny = m.nx, m.ny
    dx = m.width_mm / m.height_mm / nx
    dy = 1.0 / ny
    u = np.arange((nx + 1) * ny).reshape(ny, nx + 1)
    v = u.size + np.arange((ny + 1) * nx).reshape(ny + 1, nx)
    n = u.size + v.size
    g = np.zeros(n)
    g[u[:, 0]] = profile(ny, m.ports, 0)
    g[u[:, -1]] = profile(ny, m.ports, 1)
    fixed = np.r_[u[:, 0], u[:, -1], v[0, :], v[-1, :]]
    free = np.setdiff1d(np.arange(n), fixed)
    # Distance between tangential velocity and a no-slip wall is half a cell.
    # Boundary normal velocities have only half the dual-cell width.
    diag = np.zeros(n)
    rows, cols, vals = [], [], []

    def edges(a, b, w):
        w = np.broadcast_to(w, a.shape).ravel()
        rows.extend([a.ravel(), b.ravel()])
        cols.extend([b.ravel(), a.ravel()])
        vals.extend([-w, -w])
        diag[a] += w.reshape(a.shape)
        diag[b] += w.reshape(b.shape)

    wx = np.ones(nx + 1)
    wy = np.ones(ny + 1)
    wx[[0, -1]] = 0.5
    wy[[0, -1]] = 0.5
    edges(u[:, :-1], u[:, 1:], dy / dx)
    edges(u[:-1], u[1:], wx * dx / dy)
    edges(v[:, :-1], v[:, 1:], wy[:, None] * dy / dx)
    edges(v[:-1], v[1:], dx / dy)
    diag[u[[0, -1]]] += 2 * wx * dx / dy
    diag[v[:, [0, -1]]] += 2 * wy[:, None] * dy / dx
    lap = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsr() + diags(diag)
    cell = np.arange(nx * ny).repeat(4)
    face = np.stack([u[:, :-1], u[:, 1:], v[:-1], v[1:]], axis=-1).ravel()
    div = coo_matrix(
        (np.tile([-dy, dy, -dx, dx], nx * ny), (cell, face)), shape=(nx * ny, n)
    ).tocsr()
    weights = coo_matrix(
        (np.full(len(cell), 0.5 * dx * dy), (face, cell)), shape=(n, nx * ny)
    ).tocsr()
    return FlowGrid(m, u, v, g, free, lap, div, weights, dx, dy)


@dataclass(frozen=True)
class Flow:
    velocity: np.ndarray
    pressure: np.ndarray
    compliance: float  # nondimensional total dissipation, shared optimizer interface
    viscous: float
    porous: float
    residual: float
    mass_error: float
    work_error: float
    section_error: float


def blocks(s):
    # Rescale the continuity rows to improve conditioning. Last pressure = 0.
    f = s.free
    B = s.div[:-1] / s.dy
    return bmat([[s.lap[f][:, f], -B[:, f].T], [-B[:, f], None]], format="csr"), np.r_[
        -(s.lap @ s.boundary)[f], B @ s.boundary
    ]


def velocities(s, rho, system):
    base, rhs = system
    drag = s.weights @ s.drag(rho)
    A = base + diags(np.r_[drag[s.free], np.zeros(s.size - 1)])
    z = spsolve(A, rhs)
    if not np.isfinite(z).all():
        raise ArithmeticError("non-finite Stokes solve")
    vel = s.boundary.copy()
    vel[s.free] = z[: s.free.size]
    p = np.r_[z[s.free.size :], 0.0] / s.dy
    return vel, p


def recover_flow(s, rho, vel, p):
    friction = (s.weights @ s.drag(rho)) * vel
    viscous = s.lap @ vel
    imbalance = viscous + friction - s.div.T @ p
    loss = float(vel @ (viscous + friction))
    if loss <= 0 or not np.isfinite(loss):
        raise ArithmeticError("invalid Stokes dissipation")
    work_error = abs(float(s.boundary @ imbalance) / loss - 1.0)
    mass = float(np.max(np.abs(s.div @ vel)) / s.dy)
    sections = float(np.max(np.abs(s.dy * vel[s.u].sum(axis=0) - 1.0)))
    momentum = float(
        np.linalg.norm(imbalance[s.free]) / max(1.0, np.linalg.norm(viscous + friction))
    )
    residual = max(momentum, mass, sections, work_error)
    if not np.isfinite(residual) or residual > 1.0e-6:
        raise ArithmeticError("check momentum, divergence, flux or boundary work")
    return Flow(
        vel,
        p - p.mean(),
        loss,
        float(vel @ viscous),
        float(vel @ friction),
        residual,
        mass,
        work_error,
        sections,
    )


def solve_flow(s, rho=None, system=None):
    density = np.ones(s.size) if rho is None else np.asarray(rho, float)
    if density.shape != (s.size,) or not np.all(
        (density >= 0) & (density <= 1 + 1e-12)
    ):
        raise ValueError("one fluid fraction in [0,1] per cell is required")
    vel, p = velocities(s, density, blocks(s) if system is None else system)
    return recover_flow(s, density, vel, p)


def centers(s, flow):
    """Dimensional cell-center u and v in m/s, p in Pa."""
    u, v = flow.velocity[s.u], flow.velocity[s.v]
    return (
        (u[:, 1:] + u[:, :-1]) * 0.5 * s.model.speed,
        (v[:-1] + v[1:]) * 0.5 * s.model.speed,
        flow.pressure.reshape(u.shape[0], v.shape[1]) * s.model.pressure,
    )
