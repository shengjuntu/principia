"""Reproducible CLI/file API independent of presentation and rendering."""

import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import __version__
from .backends.scipy_sparse import solve_many
from .differentiation.gradients import combine
from .optimization.design import create_design
from .optimization.oc import Parameters, optimize
from .physics.directional import directional_compliance, survey
from .physics.elasticity import Model, beam_tip, prepare
from .physics.loads import parse_loads, prepare_loads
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
    if isinstance(config, dict) and config.get("kind") in ("flow", "flow_topology"):
        from .flow import run_flow

        return run_flow(config, folder)
    if isinstance(config, dict) and config.get("kind") == "drift":
        from .drift import run_drift

        return run_drift(config, folder)
    if isinstance(config, dict) and config.get("kind") in (
        "heat",
        "heat_topology",
        "joint",
    ):
        from .plate import run_plate

        return run_plate(config, folder)
    if not isinstance(config, dict) or config.get("kind") not in ("static", "topology"):
        raise ValueError(
            "kind must be static, topology, heat, heat_topology, joint, drift, flow or flow_topology"
        )
    topo = config["kind"] == "topology"
    keys = {"kind", "model", "loads"} | ({"design", "optimization"} if topo else set())
    extra = config.keys() - keys
    if extra:
        raise ValueError(f"unknown setting(s): {sorted(extra)}")
    if not isinstance(config.get("model"), dict):
        raise TypeError("missing model object")
    m = Model(**config["model"])
    s = prepare(m)
    cases = parse_loads(config.get("loads", [{"angle_deg": 0}]))
    f, w = prepare_loads(s, cases)
    resolved = {
        "kind": config["kind"],
        "model": asdict(m),
        "loads": [asdict(c) for c in cases],
    }
    scale = None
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
        traces = []
        for step in optimize(d, params, cases):
            traces.append(step.per_case)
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
        scale = d.scale(rho)
        # A second, full-density sheet with the same total volume and outer shape.
        # Keep the nodal loads fixed even though the thickness changes.
        thin = replace(m, thickness=m.thickness * params.fraction)
        thin_state = combine(solve_many(prepare(thin), None, f), w)
        solid = combine(solve_many(s, None, f), w)
        stats.update(
            equal_volume_thickness=thin.thickness,
            equal_volume_compliance=thin_state.compliance,
            gradient=params.gradient,
            optimizer=params.optimizer,
            iterations=step.index,
            fraction=float(rho.mean()),
            target=params.fraction,
            stop="change" if step.converged else "iteration_limit",
            max_change=step.change,
            initial=history[0][1],
            solid_compliance=solid.compliance,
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
        save_table(
            folder / "case_history.csv",
            ["iteration"] + [f"case_{i + 1}_Nmm" for i in range(len(cases))],
            ([i, *t] for i, t in enumerate(traces)),
        )
        np.savez_compressed(
            folder / "iterations.npz",
            per_case=np.asarray(traces),
            density=np.asarray(frames),
            active=s.grid.active,
            history=np.asarray(history),
            last_x=step.x,
        )
    states = solve_many(s, scale, f)
    out = []
    for i, (case, state) in enumerate(zip(cases, states)):
        loaded = replace(s, force=f[:, i])
        row = metrics(loaded, state)
        row.update(
            angle_deg=case.angle_deg,
            weight=float(w[i]),
            reaction_x=float(state.reactions[::2].sum()),
            peak_center_vm_mpa=float(state.mises.max()),
        )
        out.append(row)
        path = folder if len(cases) == 1 else folder / f"case-{i + 1:02d}"
        path.mkdir(exist_ok=True, parents=True)
        save_fields(path, loaded, state, rho)
    if len(cases) == 1:
        stats.update(out[0])
        if (
            not topo
            and cases[0].angle_deg == 0
            and m.shape == "beam"
            and m.loading == "edge"
        ):
            stats.update(
                beam_reference=beam_tip(m),
                beam_discrepancy=(states[0].compliance / m.load) / beam_tip(m) - 1.0,
            )
    else:
        agg = combine(states, w)
        stats.update(
            cells=s.size,
            dofs=len(s.force),
            compliance=agg.compliance,
            energy=float(w @ np.array([a.strain_energy for a in states])),
            residual=agg.residual,
            weighted_tip=agg.compliance / m.load,
            **{
                k: max(r[k] for r in out)
                for k in (
                    "peak_center_vm_mpa",
                    "work_error",
                    "force_error",
                    "moment_error",
                )
            },
        )
    stats["load_cases"] = out
    stats["directional"] = survey(s, scale)
    angles = np.arange(-90, 91)
    values = directional_compliance(stats["directional"]["matrix_Nmm"], angles)
    save_table(
        folder / "directions.csv",
        ["angle_deg", "compliance_Nmm", "projected_displacement_mm"],
        zip(angles, values, values / m.load),
    )
    save_table(folder / "loads.csv", out[0].keys(), (row.values() for row in out))
    write_json(folder / "config.json", resolved)
    write_json(folder / "summary.json", stats)
    return stats


def save_fields(folder, s, a, rho):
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


def save_expanded(folder, s, state):
    """Report physical external loads and equivalent initial-strain loads separately."""
    save_table(
        folder / "expanded-nodes.csv",
        [
            "x_mm",
            "y_mm",
            "ux_mm",
            "uy_mm",
            "fx_N",
            "fy_N",
            "thermal_fx_N",
            "thermal_fy_N",
            "rx_N",
            "ry_N",
        ],
        np.column_stack(
            [
                s.grid.xy,
                *[
                    a.reshape(-1, 2)
                    for a in (
                        state.displacement,
                        s.force,
                        state.thermal_force,
                        state.reactions,
                    )
                ],
            ]
        ),
    )
    save_table(
        folder / "expanded-stress.csv",
        ["cx_mm", "cy_mm", "sx_MPa", "sy_MPa", "txy_MPa", "vm_MPa"],
        np.column_stack([s.grid.centers, state.stress, state.mises]),
    )
    np.savez_compressed(
        folder / "expanded.npz",
        xy=s.grid.xy,
        cells=s.grid.cells,
        displacement=state.displacement,
        thermal_force=state.thermal_force,
        force=s.force,
        reactions=state.reactions,
        stress=state.stress,
        vm=state.mises,
    )
