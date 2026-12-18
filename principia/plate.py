"""Steady heat conduction and shared-density thermal/structural experiments."""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import __version__
from .backends.scipy_sparse import solve_many
from .differentiation.gradients import combine
from .differentiation.thermal import (
    joint_evaluator,
    make_heat_evaluator,
    thermal_design,
)
from .experiments import save_expanded, save_fields, save_table, write_json
from .optimization.design import create_design
from .optimization.oc import Parameters, iterate
from .physics.elasticity import Model, check_number, prepare
from .physics.expansion import probe, solve_expanded
from .physics.loads import parse_loads, prepare_loads
from .physics.thermal import Thermal, heat_metrics, prepare_heat, solve_heat
from .validation.checks import metrics


def save_temperature(folder, heat, state, rho, scale):
    temp = state.rise + heat.spec.sink_c
    k = heat.spec.conductivity * scale
    save_table(
        folder / "temperatures.csv",
        ["x_mm", "y_mm", "T_C", "input_W", "extracted_W"],
        np.column_stack([heat.grid.xy, temp, heat.force, state.extracted]),
    )
    save_table(
        folder / "flux.csv",
        ["cx_mm", "cy_mm", "density", "conductivity_W_mK", "qx_W_m2", "qy_W_m2"],
        np.column_stack([heat.grid.centers, rho, k, state.flux]),
    )
    np.savez_compressed(
        folder / "thermal.npz",
        xy=heat.grid.xy,
        cells=heat.grid.cells,
        active=heat.grid.active,
        temperature=temp,
        rise=state.rise,
        heat=heat.force,
        extracted=state.extracted,
        sink=heat.fixed,
        flux=state.flux,
        conductivity=k,
        rho=rho,
    )


def plate_design(s, heat, config):
    design = config.get("design", {})
    params = config.get("optimization", {})
    if not isinstance(design, dict) or not isinstance(params, dict):
        raise TypeError("design and optimization must be objects")
    if config["kind"] == "heat_topology" and design.keys() - {"radius"}:
        raise ValueError(
            "heat_topology uses thermal.penalty and thermal.floor, design accepts radius only"
        )
    d = create_design(s, **design)
    return d, thermal_design(d, heat), Parameters(**params)


def run_plate(config, folder):
    kind = config["kind"]
    joint = kind == "joint"
    if kind not in ("heat", "heat_topology", "joint"):
        raise ValueError("unknown plate experiment")
    keys = {"kind", "model", "thermal"}
    if kind != "heat":
        keys.update(["design", "optimization"])
    if joint:
        keys.update(["loads", "thermal_weight", "expansion_per_k"])
    if config.keys() - keys:
        raise ValueError(f"unknown settings {sorted(config.keys() - keys)}")
    if not isinstance(config.get("model"), dict) or not isinstance(
        config.get("thermal"), dict
    ):
        raise TypeError("a plate needs model and thermal objects")
    m = Model(**config["model"])
    spec = Thermal(**config["thermal"])
    s = prepare(m)
    heat = prepare_heat(s, spec)
    resolved = {"kind": kind, "model": asdict(m), "thermal": asdict(spec)}
    stats = {
        "version": __version__,
        **resolved,
        "cells": s.size,
        "thermal_dofs": len(heat.force),
    }
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rho = np.ones(s.size)
    scale = rho
    if kind != "heat":
        d, hd, params = plate_design(s, heat, config)
        resolved["optimization"] = asdict(params)
        resolved["design"] = {"radius": config.get("design", {}).get("radius", 1.6)}
        if joint:
            if "expansion_per_k" in config:
                check_number(config["expansion_per_k"], "expansion_per_k")
                resolved["expansion_per_k"] = stats["expansion_per_k"] = config[
                    "expansion_per_k"
                ]
            weight = config.get("thermal_weight", 0.5)
            check_number(weight, "thermal_weight")
            if not 0 <= weight <= 1:
                raise ValueError("thermal_weight must be in [0,1]")
            cases = parse_loads(config.get("loads", [{"angle_deg": 0}]))
            resolved["loads"] = [asdict(c) for c in cases]
            resolved["thermal_weight"] = weight
            resolved["design"].update(power=d.power, floor=d.floor)
            evaluate, (mref, tref) = joint_evaluator(
                d, hd, params.gradient, cases, weight
            )
            stats.update(
                thermal_weight=weight,
                reference_mechanical_Nmm=mref,
                reference_thermal_WK=tref,
            )
        else:
            evaluate = make_heat_evaluator(hd, params.gradient)
        history = []
        frames = []
        for step in iterate(d, params, evaluate):
            history.append(
                (
                    step.index,
                    step.value,
                    float(step.rho.mean()),
                    step.change,
                    step.residual,
                    *step.per_case,
                )
            )
            frames.append(step.rho.astype(np.float32))
        rho = step.rho
        scale = hd.scale(rho)
        stats.update(
            optimizer=params.optimizer,
            gradient=params.gradient,
            iterations=step.index,
            initial=history[0][1],
            objective=step.value,
            fraction=float(rho.mean()),
            target=params.fraction,
            max_change=step.change,
            stop="change" if step.converged else "iteration_limit",
        )
        columns = [
            "iteration",
            "objective",
            "volume_fraction",
            "max_change",
            "relative_residual",
        ]
        if joint:
            columns.append("mechanical_compliance_Nmm")
        columns.append("thermal_compliance_WK")
        save_table(folder / "iterations.csv", columns, history)
        np.savez_compressed(
            folder / "iterations.npz",
            density=np.asarray(frames),
            history=np.asarray(history),
            columns=columns,
            active=s.grid.active,
            last_x=step.x,
        )
    state = solve_heat(heat, scale)
    save_temperature(folder, heat, state, rho, scale)
    stats.update(heat_metrics(heat, state), residual=state.residual)
    if joint:
        f, w = prepare_loads(s, cases)
        solutions = solve_many(s, d.scale(rho), f)
        mech = combine(solutions, w)
        per_case = []
        for i, (case, a) in enumerate(zip(cases, solutions)):
            loaded = replace(s, force=f[:, i])
            path = folder / f"case-{i + 1:02d}"
            path.mkdir(exist_ok=True, parents=True)
            save_fields(path, loaded, a, rho)
            row = metrics(loaded, a)
            row.update(angle_deg=case.angle_deg, weight=float(w[i]))
            if "expansion_per_k" in config:
                hot = solve_expanded(
                    loaded, state.rise, config["expansion_per_k"], d.scale(rho)
                )
                save_expanded(path, loaded, hot)
                measured = probe(s)
                cold_xy = 1000 * (measured @ a.displacement)
                hot_xy = 1000 * (measured @ hot.displacement)
                row.update(
                    cold_x_um=float(cold_xy[0]),
                    cold_y_um=float(cold_xy[1]),
                    expanded_x_um=float(hot_xy[0]),
                    expanded_y_um=float(hot_xy[1]),
                    expanded_residual=hot.residual,
                    expanded_energy_Nmm=hot.strain_energy,
                    expanded_peak_center_vm_mpa=float(hot.mises.max()),
                )
            per_case.append(row)
        save_table(
            folder / "loads.csv", per_case[0].keys(), (row.values() for row in per_case)
        )
        stats.update(
            mechanical_compliance_Nmm=mech.compliance,
            weighted_displacement_mm=mech.compliance / m.load,
            load_cases=per_case,
            mechanical_dofs=len(s.force),
            residual=max(
                mech.residual,
                state.residual,
                max(r.get("expanded_residual", 0) for r in per_case),
            ),
        )
        val = (1 - weight) * mech.compliance / mref + weight * state.compliance / tref
    else:
        val = state.compliance
    if kind != "heat" and not np.isclose(
        val, stats["objective"], rtol=1.0e-7, atol=0.0
    ):
        raise ArithmeticError("final field and optimization objective disagree")
    write_json(folder / "config.json", resolved)
    write_json(folder / "summary.json", stats)
    return stats


def plate_config(weight=0.5, optimizer="mma"):
    return {
        "kind": "joint",
        "model": {
            "nx": 48,
            "ny": 24,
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
            "conductivity": 200.0,
            "power_w": 6.0,
            "sink_c": 25.0,
            "source_width": 10.0,
            "floor": 0.0002,
            "penalty": 3.0,
        },
        "design": {"radius": 1.65, "power": 3.0, "floor": 1.0e-6},
        "thermal_weight": weight,
        "optimization": {
            "fraction": 0.4,
            "iterations": 500,
            "move": 0.18,
            "tolerance": 0.005,
            "optimizer": optimizer,
        },
    }


def plate_configs():
    for method in ("mma", "oc"):
        for pct in (0, 25, 50, 75, 100):
            yield f"{method}-{pct}", plate_config(pct / 100, method)


def study(folder):
    folder = Path(folder)
    rows = []
    for name, cfg in plate_configs():
        stats = run_plate(cfg, folder / name)
        t = stats["source_c"]
        u = stats["weighted_displacement_mm"] * 1000
        print(
            f"{name}  {stats['iterations']} iterations, {stats['stop']}, {t:.2f} C, {u:.3f} um",
            flush=True,
        )
        if (
            stats["residual"] > 1e-6
            or abs(stats["fraction"] - stats["target"]) > 1.0e-7
        ):
            raise ArithmeticError("failed plate equilibrium or volume check")
        keys = (
            "optimizer",
            "thermal_weight",
            "iterations",
            "stop",
            "fraction",
            "objective",
            "source_c",
            "peak_c",
            "resistance_K_W",
            "weighted_displacement_mm",
            "extracted_W",
            "heat_balance_error",
            "residual",
        )
        rows.append([stats[k] for k in keys])
    save_table(folder / "plates.csv", keys, rows)
    return folder / "plates.csv"
