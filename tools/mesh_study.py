"""Re-optimize the two 25% brackets while holding physical lengths fixed."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from principia.experiments import run_case, save_table


def evaluate(n, folder):
    if n < 40 or n % 5:
        raise ValueError("use a multiple of 5, at least 40")
    # Keep the same 100 mm boundary, 10/3 mm load footprint and 2.75 mm filter.
    cfg = {
        "kind": "topology",
        "model": {
            "nx": n,
            "ny": n,
            "width": 100.0,
            "height": 100.0,
            "shape": "bracket",
            "loading": "patch",
            "patch_width": 10.0 / 3.0,
        },
        "design": {"radius": 2.75 * n / 100.0},
        "optimization": {"fraction": 0.25, "iterations": 700, "tolerance": 0.01},
    }
    single = run_case(cfg, folder / f"single-{n}")
    joint = run_case(
        {**cfg, "loads": [{"angle_deg": 0}, {"angle_deg": 90}]}, folder / f"joint-{n}"
    )

    def values(info):
        return np.diag(info["directional"]["matrix_Nmm"]) * 1000 / info["model"]["load"]

    s, j = values(single), values(joint)
    return {
        "grid_n": n,
        "patch_mm": 10.0 / 3.0,
        "filter_mm": 2.75,
        "single_steps": single["iterations"],
        "joint_steps": joint["iterations"],
        "single_stop": single["stop"],
        "joint_stop": joint["stop"],
        "single_vertical_um": s[0],
        "joint_vertical_um": j[0],
        "vertical_change_pct": 100 * (j[0] / s[0] - 1),
        "single_horizontal_um": s[1],
        "joint_horizontal_um": j[1],
        "horizontal_change_pct": 100 * (j[1] / s[1] - 1),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("out/mesh-study"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[50, 60, 80])
    args = parser.parse_args()
    rows = []
    for n in args.sizes:
        r = evaluate(n, args.out)
        rows.append(r)
        print(
            f"{n} x {n}  stops {r['single_stop']}, {r['joint_stop']}  vertical {r['vertical_change_pct']:+.2f}%  horizontal {r['horizontal_change_pct']:+.2f}%",
            flush=True,
        )
    save_table(
        args.out / "mesh-study.csv", rows[0].keys(), (row.values() for row in rows)
    )
    return (
        0 if all(r["single_stop"] == r["joint_stop"] == "change" for r in rows) else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
