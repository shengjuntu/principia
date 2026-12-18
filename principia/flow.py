"""Stokes experiments, controlled initial layouts and dimensional output."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import __version__
from .differentiation.flow import flow_evaluator, fluid_design
from .experiments import save_table, write_json
from .optimization.oc import Parameters, iterate
from .physics.flow import Channel, centers, prepare_flow, solve_flow


def initial_layout(d, kind, fraction):
    """Equal filtered volume for every start. No walls or connectivity are fixed."""
    s = d.system
    m = s.model
    if kind == "uniform":
        return np.full(s.size, fraction)
    if kind not in ("parallel", "joined") or m.ports != "double":
        raise ValueError("parallel and joined starts require double ports")
    length = m.width_mm / m.height_mm
    x = (np.arange(m.nx) + 0.5) * s.dx
    left = (np.arange(m.ny) / m.ny)[:, None]
    c = np.full_like(x, 0.25)
    if kind == "joined":
        c = fraction / 4 + (0.25 - fraction / 4) * np.clip(
            1 - np.minimum(x, length - x) / min(0.48 * length, 0.52), 0, 1
        )
    patch = sum(
        np.clip(
            np.minimum(left + s.dy, 0.5 + sign * c + fraction / 4)
            - np.maximum(left, 0.5 + sign * c - fraction / 4),
            0,
            s.dy,
        )
        / s.dy
        for sign in (-1, 1)
    )
    pattern = patch.ravel()
    center = d.volume_gradient @ pattern
    contrast = min(
        0.75,
        (fraction - 0.001) / max(center, 1e-12),
        (1 - fraction) / max(1.0 - center, 1e-12),
    )
    return np.clip(fraction + contrast * (pattern - center), 0.001, 1.0)


def metrics(s, state):
    m = s.model
    u, v, p = centers(s, state)
    return {
        "power_nw": state.compliance * m.power,
        "effective_drop_pa": state.compliance * m.pressure,
        "viscous_nw": state.viscous * m.power,
        "porous_nw": state.porous * m.power,
        "max_speed_mm_s": float(1000 * np.hypot(u, v).max()),
        "cell_pressure_range_pa": float(np.ptp(p)),
        "residual": state.residual,
        "mass_error": state.mass_error,
        "section_error": state.section_error,
        "work_error": state.work_error,
    }


def save_flow(folder, s, state, rho):
    m = s.model
    u, v, p = centers(s, state)
    uf, vf = state.velocity[s.u] * m.speed, state.velocity[s.v] * m.speed
    y, x = np.indices((m.ny, m.nx))
    save_table(
        folder / "flow.csv",
        ["x_mm", "y_mm", "fluid_fraction", "u_m_s", "v_m_s", "p_Pa"],
        np.column_stack(
            [
                ((x + 0.5) * m.width_mm / m.nx).ravel(),
                ((y + 0.5) * m.height_mm / m.ny).ravel(),
                rho,
                u.ravel(),
                v.ravel(),
                p.ravel(),
            ]
        ),
    )
    flux = uf.sum(axis=0) * m.span_mm * m.height_mm * 1000 / m.ny
    save_table(
        folder / "sections.csv",
        ["x_mm", "flow_ul_s"],
        zip(np.linspace(0, m.width_mm, m.nx + 1), flux),
    )
    np.savez_compressed(
        folder / "flow.npz",
        u=u,
        v=v,
        pressure=p,
        u_face=uf,
        v_face=vf,
        rho=rho.reshape(m.ny, m.nx),
        flux_ul_s=flux,
    )


def run_flow(config, folder):
    topo = config["kind"] == "flow_topology"
    keys = {"kind", "model"}
    if topo:
        keys.update(["optimization", "design"])
    if config.keys() - keys or not isinstance(config.get("model"), dict):
        raise ValueError("flow needs a model and supported experiment settings")
    m = Channel(**config["model"])
    s = prepare_flow(m)
    resolved = {"kind": config["kind"], "model": asdict(m)}
    info = {
        "version": __version__,
        **resolved,
        "cells": s.size,
        "unknowns": len(s.free) + s.size - 1,
    }
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rho = np.ones(s.size)
    if topo:
        opts = config.get("design", {})
        if not isinstance(opts, dict) or opts.keys() - {"radius", "start"}:
            raise ValueError("flow design accepts radius and start only")
        params = Parameters(**config.get("optimization", {}))
        radius = opts.get("radius", 1.4)
        start = opts.get("start", "uniform")
        d = fluid_design(s, radius)
        x = initial_layout(d, start, params.fraction)
        evaluate = flow_evaluator(d, params.gradient)
        hist = []
        frames = []
        for step in iterate(d, params, evaluate, initial=x):
            hist.append(
                [
                    step.index,
                    step.value,
                    step.value * m.power,
                    step.rho.mean(),
                    step.change,
                    step.residual,
                ]
            )
            frames.append(step.rho.astype(np.float32))
        rho = step.rho
        resolved.update(
            design={"radius": radius, "start": start}, optimization=asdict(params)
        )
        info.update(
            start=start,
            optimizer=params.optimizer,
            gradient=params.gradient,
            iterations=step.index,
            stop="change" if step.converged else "iteration_limit",
            max_change=step.change,
            objective=step.value,
            initial_power_nw=hist[0][2],
            fraction=float(rho.mean()),
            target=params.fraction,
        )
        cols = [
            "iteration",
            "objective",
            "power_nW",
            "fluid_fraction",
            "max_change",
            "relative_residual",
        ]
        save_table(folder / "iterations.csv", cols, hist)
        np.savez_compressed(
            folder / "iterations.npz",
            history=hist,
            columns=cols,
            density=np.asarray(frames),
            last_x=step.x,
            initial_x=x,
        )
    state = solve_flow(s, rho)
    if topo and not np.isclose(state.compliance, info["objective"], rtol=1e-10):
        raise ArithmeticError("final flow does not match objective")
    info.update(metrics(s, state))
    save_flow(folder, s, state, rho)
    write_json(folder / "summary.json", info)
    write_json(folder / "config.json", resolved)
    return info


# All length pairs keep the same physical port widths and filter radius.
LENGTHS = {"short": 13 / 12, "medium": 1.5, "long": 2.0}


def flow_config(length="long", start="joined", ny=24):
    width = LENGTHS[length]
    return {
        "kind": "flow_topology",
        "model": asdict(Channel(nx=round(ny * width), ny=ny, width_mm=width)),
        "design": {"start": start, "radius": 1.4 * ny / 24},
        "optimization": {
            "fraction": 1 / 3,
            "iterations": 400,
            "optimizer": "mma",
            "move": 0.12,
            "tolerance": 0.006,
        },
    }


def flow_study(folder, heights=(24,), lengths=tuple(LENGTHS)):
    folder = Path(folder)
    rows = []
    for n in heights:
        for name in lengths:
            pair = []
            for start in ("parallel", "joined"):
                cfg = flow_config(name, start, n)
                r = run_flow(cfg, folder / f"{name}-{n}-{start}")
                pair.append(r)
                print(
                    name,
                    n,
                    start,
                    r["iterations"],
                    r["stop"],
                    round(r["power_nw"], 4),
                    flush=True,
                )
            a, b = pair
            rows.append(
                {
                    "length": name,
                    "width_mm": a["model"]["width_mm"],
                    "nx": a["model"]["nx"],
                    "ny": n,
                    "parallel_nw": a["power_nw"],
                    "joined_nw": b["power_nw"],
                    "saving_pct": 100 * (1 - b["power_nw"] / a["power_nw"]),
                    "parallel_fraction": a["fraction"],
                    "joined_fraction": b["fraction"],
                    "parallel_steps": a["iterations"],
                    "joined_steps": b["iterations"],
                    "parallel_stop": a["stop"],
                    "joined_stop": b["stop"],
                    "max_residual": max(a["residual"], b["residual"]),
                }
            )
    save_table(folder / "comparison.csv", rows[0].keys(), (r.values() for r in rows))
    return folder / "comparison.csv"
