"""Reproducible CLI/file API independent of presentation and rendering."""

import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import __version__
from .backends.scipy_sparse import solve
from .optimization.design import create_design
from .optimization.oc import Parameters, optimize
from .physics.elasticity import Model, beam_tip, prepare
from .validation.checks import metrics


def write_json(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def save_table(path, names, values):
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        writer.writerows(values)


def run_case(config, folder):
    """Run one static or optimal-design case. All reported fields use the final design."""
    if not isinstance(config, dict) or config.get("kind") not in ("static", "topology"):
        raise ValueError("kind must be static or topology")
    topo = config["kind"] == "topology"
    keys = {"kind", "model"} | ({"design", "optimization"} if topo else set())
    extra = config.keys() - keys
    if extra:
        raise ValueError(f"unknown setting(s): {sorted(extra)}")
    if not isinstance(config.get("model"), dict):
        raise TypeError("missing model object")
    m = Model(**config["model"])
    s = prepare(m)
    resolved = {"kind": config["kind"], "model": asdict(m)}
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    stats = {"version": __version__, "model": asdict(m), "kind": config["kind"]}
    rho = np.ones(s.size)
    if topo:
        if not all(
            isinstance(config.get(key, {}), dict) for key in ("design", "optimization")
        ):
            raise ValueError("design and optimization must be JSON objects")
        d = create_design(s, **config.get("design", {}))
        params = Parameters(**config.get("optimization", {}))
        resolved.update(
            design={
                "radius": config.get("design", {}).get("radius", 1.6),
                "power": d.power,
                "floor": d.floor,
            },
            optimization=asdict(params),
        )
        history = []
        frames = []
        for step in optimize(d, params):
            history.append(
                (
                    step.index,
                    step.value,
                    float(step.rho.mean()),
                    step.change,
                    step.residual,
                )
            )
            frames.append(step.rho.astype(np.float32))
        rho = step.rho
        a = solve(s, d.scale(rho))
        # A second, full-density sheet with the same total volume and outer shape.
        # Keep the nodal loads fixed even though the thickness changes.
        thin = replace(m, thickness=m.thickness * params.fraction)
        thin_state = solve(prepare(thin))
        stats.update(
            equal_volume_thickness=thin.thickness,
            equal_volume_compliance=thin_state.compliance,
            gradient=params.gradient,
            iterations=step.index,
            fraction=float(rho.mean()),
            target=params.fraction,
            stop="change" if step.converged else "iteration_limit",
            max_change=step.change,
            initial=history[0][1],
            solid_compliance=solve(s).compliance,
        )
        save_table(
            folder / "iterations.csv",
            (
                "iteration",
                "compliance_Nmm",
                "volume_fraction",
                "max_change",
                "relative_residual",
            ),
            history,
        )
        np.savez_compressed(
            folder / "iterations.npz",
            density=np.asarray(frames),
            active=s.grid.active,
            history=np.asarray(history),
            last_x=step.x,
        )
    else:
        a = solve(s)
        if m.shape == "beam" and m.loading == "edge":
            stats.update(
                beam_reference=beam_tip(m),
                beam_discrepancy=(a.compliance / m.load) / beam_tip(m) - 1.0,
            )
    stats.update(metrics(s, a))
    stats["peak_center_vm_mpa"] = float(a.mises.max())
    write_json(folder / "config.json", resolved)
    write_json(folder / "summary.json", stats)
    save_table(
        folder / "nodes.csv",
        ["x_mm", "y_mm", "ux_mm", "uy_mm", "fx_N", "fy_N", "rx_N", "ry_N"],
        np.column_stack(
            (
                s.grid.xy,
                a.displacement.reshape(-1, 2),
                s.force.reshape(-1, 2),
                a.reactions.reshape(-1, 2),
            )
        ),
    )
    save_table(
        folder / "elements.csv",
        ["cx_mm", "cy_mm", "density", "sx_MPa", "sy_MPa", "txy_MPa", "vm_MPa"],
        np.column_stack((s.grid.centers, rho, a.stress, a.mises)),
    )
    np.savez_compressed(
        folder / "fields.npz",
        xy=s.grid.xy,
        cells=s.grid.cells,
        active=s.grid.active,
        fixed=s.fixed,
        force=s.force,
        displacement=a.displacement,
        reactions=a.reactions,
        stress=a.stress,
        vm=a.mises,
        rho=rho,
    )
    return stats
