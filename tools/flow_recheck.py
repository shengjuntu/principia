"""Recompute fixed, equal-area binary layouts on a finer grid with larger drag."""

import json
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from principia.experiments import save_table
from principia.flow import LENGTHS, metrics
from principia.physics.flow import Channel, prepare_flow, solve_flow


def binary_layout(rho):
    """Preserve the exact one-third area of this benchmark, using stable tie breaks."""
    if rho.size % 3 or not np.isclose(rho.mean(), 1 / 3, atol=1e-8, rtol=0):
        raise ValueError(
            "requires a one-third fluid area and a multiple of three cells"
        )
    selected = np.argsort(-rho.ravel(), kind="stable")[: rho.size // 3]
    m = np.zeros(rho.size)
    m[selected] = 1.0
    return m.reshape(rho.shape)


def check_pair(root, name, ny):
    row = {"length": name, "design_ny": ny, "recheck_ny": 2 * ny}
    for start in ("parallel", "joined"):
        path = root / f"{name}-{ny}-{start}"
        spec = json.loads((path / "config.json").read_text())
        m = Channel(**spec["model"])
        with np.load(path / "flow.npz") as f:
            binary = binary_layout(f["rho"]).repeat(2, axis=0).repeat(2, axis=1)
        s = prepare_flow(replace(m, nx=m.nx * 2, ny=m.ny * 2, resistance=1e6))
        if not np.all(binary[s.boundary[s.u[:, 0]] > 0, 0]) or not np.all(
            binary[s.boundary[s.u[:, -1]] > 0, -1]
        ):
            raise ValueError("thresholding blocked part of a port")
        r = solve_flow(s, binary.ravel())
        row[start + "_nw"] = metrics(s, r)["power_nw"]
        row[start + "_residual"] = r.residual
    row["saving_pct"] = 100 * (1 - row["joined_nw"] / row["parallel_nw"])
    return row


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("out/channels"))
    args = parser.parse_args()
    rows = []
    for n in [24, 36, 48]:
        for name in LENGTHS:
            row = check_pair(args.root, name, n)
            print(name, n, round(row["saving_pct"], 3), flush=True)
            rows.append(row)
    save_table(args.root / "binary.csv", rows[0].keys(), (r.values() for r in rows))


if __name__ == "__main__":
    main()
