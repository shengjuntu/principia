"""Planar force directions at an unchanged loading patch."""

from dataclasses import dataclass

import numpy as np

from .elasticity import check_number


@dataclass(frozen=True)
class LoadCase:
    """Angle measured in degrees from down towards right, at fixed force magnitude."""

    angle_deg: float = 0.0
    weight: float = 1.0

    def __post_init__(self):
        check_number(self.angle_deg, "angle_deg")
        check_number(self.weight, "weight")
        if self.weight <= 0 or not -180 <= self.angle_deg <= 180:
            raise ValueError("load angles must be in [-180, 180] and weights positive")


def parse_loads(config):
    if not isinstance(config, list) or not config:
        raise ValueError("loads requires a nonempty array of load cases")
    if not all(isinstance(item, dict) and "angle_deg" in item for item in config):
        raise ValueError("each load must include angle_deg")
    return tuple(LoadCase(**item) for item in config)


def load_basis(s):
    """Two orthogonal force columns sharing one location and nodal weights."""
    down = s.force
    right = np.zeros_like(down)
    right[::2] = -down[1::2]
    return np.column_stack((down, right))


def directions(angles):
    a = np.deg2rad(angles)
    t = np.stack([np.cos(a), np.sin(a)], axis=0)
    return np.where(np.abs(t) < 1e-15, 0.0, t)


def prepare_loads(s, cases):
    if len(cases) == 0:
        raise ValueError("at least one load is required")
    weights = np.array([c.weight for c in cases], dtype=float)
    weights /= weights.max()
    weights /= weights.sum()
    forces = load_basis(s) @ directions([c.angle_deg for c in cases])
    return forces, weights
