"""Two independent heater responses, forward evaluation and bounded inverse design."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from . import __version__
from .backends.scipy_sparse import solve_many
from .experiments import save_expanded, save_table, write_json
from .physics.elasticity import Model, check_number, prepare
from .physics.expansion import coupling, probe, solve_expanded
from .physics.thermal import Temperature, Thermal, prepare_heat, solve_heat
from .plate import save_temperature


@dataclass(frozen=True)
class Actuation:
    offset_mm: float
    expansion_per_k: float = 23e-6
    lower_fraction: float | None = None
    target_y_um: float = 0.0

    def __post_init__(self):
        for k in ("offset_mm", "expansion_per_k", "target_y_um"):
            check_number(getattr(self, k), k)
        if self.offset_mm <= 0:
            raise ValueError("offset_mm must be positive")
        if self.lower_fraction is not None:
            check_number(self.lower_fraction, "lower_fraction")
            if not 0 <= self.lower_fraction <= 1:
                raise ValueError("lower_fraction must be between zero and one")


@dataclass(frozen=True)
class Basis:
    rise: np.ndarray
    motion: np.ndarray
    tip: np.ndarray
    heat: np.ndarray
    residual: float


def responses(s, spec, act):
    """Columns are load only, upper heater at 1 W, lower heater at 1 W."""
    if (
        s.model.shape != "beam"
        or spec.source_width is None
        or spec.source_width > 2 * act.offset_mm
    ):
        raise ValueError(
            "drift requires a rectangular plate and two disjoint heat patches with source_width"
        )
    unit = replace(spec, power_w=1.0)
    heaters = [prepare_heat(s, unit, offset=sign * act.offset_mm) for sign in (1, -1)]
    heat = np.column_stack([h.force for h in heaters])
    temps = [solve_heat(h) for h in heaters]
    rise = np.column_stack([state.rise for state in temps])
    thermal = coupling(s, act.expansion_per_k) @ rise
    states = solve_many(s, None, np.column_stack([s.force, thermal]))
    motion = np.column_stack([a.displacement for a in states])
    tip = (probe(s) @ motion) * 1000
    return Basis(rise, motion, tip, heat, max(a.residual for a in temps + list(states)))


def inverse(tip, power, target):
    """Project the unconstrained split onto [0,1]. Flat response uses an even split."""
    cold, upper, lower = map(float, tip[1])
    y0 = cold + power * upper
    span = power * (lower - upper)
    best = 0.5 if abs(span) < 1e-12 else float(np.clip((target - y0) / span, 0, 1))
    error = y0 + best * span - target
    gap = target - cold
    gain = max(upper, lower) if gap > 0 else min(upper, lower)
    required = 0.0 if abs(gap) < 1e-12 else gap / gain if gap * gain > 0 else None
    return {
        "best_fraction": best,
        "target_reachable": abs(error) < 1e-8,
        "best_error_um": error,
        "minimum_power_w": required,
    }


def run_drift(config, folder):
    if (
        set(config) != {"kind", "model", "thermal", "actuation"}
        or config["kind"] != "drift"
    ):
        raise ValueError("drift needs only kind, model, thermal and actuation")
    m = Model(**config["model"])
    s = prepare(m)
    act = Actuation(**config["actuation"])
    thermal = config["thermal"]
    if not isinstance(thermal, dict) or thermal.keys() - {
        "power_w",
        "sink_c",
        "source_width",
        "conductivity",
    }:
        raise ValueError(
            "drift supports power_w, sink_c, source_width and conductivity"
        )
    power = thermal.get("power_w", 12.0)
    check_number(power, "power_w")
    if power < 0:
        raise ValueError("power_w cannot be negative")
    spec = Thermal(**{**thermal, "power_w": 1.0})
    basis = responses(s, spec, act)
    plan = inverse(basis.tip, power, act.target_y_um)
    fraction = (
        act.lower_fraction if act.lower_fraction is not None else plan["best_fraction"]
    )
    distribution = np.array([1 - fraction, fraction])
    coeff = np.r_[1.0, power * distribution]
    # Independently solve the selected loads to check superposition and recover stress.
    heat = prepare_heat(s, spec)
    if power:
        heat = replace(
            heat, force=basis.heat @ coeff[1:], spec=replace(spec, power_w=power)
        )
        temp = solve_heat(heat)
    else:
        heat = replace(heat, force=np.zeros_like(heat.force))
        temp = Temperature(
            np.zeros_like(heat.force),
            np.zeros_like(heat.force),
            np.zeros((s.size, 2)),
            0.0,
            np.zeros(s.size),
            0.0,
            0.0,
            0.0,
        )
    state = solve_expanded(s, temp.rise, act.expansion_per_k)
    gap_mm = float(np.max(abs(basis.motion @ coeff - state.displacement)))
    gap_k = float(np.max(abs(basis.rise @ coeff[1:] - temp.rise)))
    if gap_mm > 1e-8 or gap_k > 1e-7:
        raise ArithmeticError("direct and superposed fields disagree")
    tip = probe(s) @ state.displacement * 1000
    resolved = {
        "kind": "drift",
        "model": asdict(m),
        "thermal": {
            "conductivity": spec.conductivity,
            "power_w": power,
            "sink_c": spec.sink_c,
            "source_width": spec.source_width,
        },
        "actuation": asdict(act),
    }
    info = {
        **resolved,
        "version": __version__,
        **plan,
        "lower_fraction": fraction,
        "upper_w": float(coeff[1]),
        "lower_w": float(coeff[2]),
        "tip_basis_um": basis.tip.tolist(),
        "x_um": float(tip[0]),
        "y_um": float(tip[1]),
        "target_error_um": float(tip[1] - act.target_y_um),
        "peak_c": spec.sink_c + float(temp.rise.max()),
        "extracted_w": float(temp.extracted.sum()),
        "superposition_mm": gap_mm,
        "superposition_k": gap_k,
        "force_error": state.force_error,
        "moment_error": state.moment_error,
        "heat_balance_error": temp.balance,
        "strain_energy_Nmm": state.strain_energy,
        "residual": max(basis.residual, state.residual, temp.residual),
    }
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    save_temperature(folder, heat, temp, np.ones(s.size), np.ones(s.size))
    save_expanded(folder, s, state)
    write_json(folder / "config.json", resolved)
    write_json(folder / "summary.json", info)
    np.savez_compressed(
        folder / "basis.npz",
        rise=basis.rise,
        motion=basis.motion,
        tip=basis.tip,
        heat=basis.heat,
    )
    rows = []
    for pct in range(101):
        f = pct / 100
        x, y = basis.tip @ np.array([1, power * (1 - f), power * f])
        rows.append((f, power * (1 - f), power * f, x, y, y - act.target_y_um))
    save_table(
        folder / "split.csv",
        ["lower_fraction", "upper_W", "lower_W", "x_um", "y_um", "error_um"],
        rows,
    )
    return info


def drift_config(ny=48):
    return {
        "kind": "drift",
        "model": {
            "nx": 2 * ny,
            "ny": ny,
            "width": 120.0,
            "height": 60.0,
            "thickness": 4.0,
            "loading": "patch",
            "patch_width": 10.0,
            "load": 20.0,
            "young": 70000.0,
            "nu": 0.3,
        },
        "thermal": {
            "power_w": 12.0,
            "sink_c": 25.0,
            "source_width": 10.0,
            "conductivity": 200.0,
        },
        "actuation": {
            "offset_mm": 25.0,
            "expansion_per_k": 23e-6,
            "target_y_um": 0.0,
            "lower_fraction": None,
        },
    }


def study_drift(folder):
    folder = Path(folder)
    rows = []
    for ny in [12, 24, 48, 72]:
        r = run_drift(drift_config(ny), folder / f"mesh-{ny}")
        cold, top, bottom = r["tip_basis_um"][1]
        power = r["thermal"]["power_w"]
        rows.append(
            (
                2 * ny,
                ny,
                cold,
                cold + power * top,
                cold + power * bottom,
                r["lower_fraction"],
                r["minimum_power_w"],
                r["x_um"],
                r["y_um"],
                r["residual"],
            )
        )
        print(
            f"{2 * ny} x {ny}   lower {100 * r['lower_fraction']:.3f}%   x {r['x_um']:.4f} um   y {r['y_um']:.4g} um",
            flush=True,
        )
    save_table(
        folder / "drift-mesh.csv",
        [
            "nx",
            "ny",
            "cold_y_um",
            "upper_y_um",
            "lower_y_um",
            "best_lower_fraction",
            "minimum_power_W",
            "x_um",
            "best_y_um",
            "residual",
        ],
        rows,
    )
    return folder / "drift-mesh.csv"
