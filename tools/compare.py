"""Run both engines on the same JSON case and compare their OC trajectories."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from principia.experiments import run_case, write_json


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/compare.json"))
    parser.add_argument("--out", type=Path, default=Path("out/comparison"))
    parser.add_argument("--engine", choices=("jax", "jax-sparse"), default="jax")
    args = parser.parse_args()
    engine = args.engine
    base = json.loads(args.config.read_text(encoding="utf-8-sig"))
    info = {}
    for method in ("analytical", engine):
        cfg = {
            **base,
            "optimization": {**base.get("optimization", {}), "gradient": method},
        }
        info[method] = run_case(cfg, args.out / method)
    with (
        np.load(args.out / "analytical/iterations.npz") as a,
        np.load(args.out / engine / "iterations.npz") as b,
    ):
        n = min(len(a["history"]), len(b["history"]))
        values = a["history"][:n, 1]
        other = b["history"][:n, 1]
        comparison = {
            "steps": {k: r["iterations"] for k, r in info.items()},
            "stop": {k: r["stop"] for k, r in info.items()},
            "compared_states_including_initial": n,
            "last_compliance_Nmm": {k: r["compliance"] for k, r in info.items()},
            "max_relative_compliance_gap_on_common_steps": float(
                np.max(np.abs(other / values - 1))
            ),
            "max_abs_last_design_gap": float(np.max(np.abs(a["last_x"] - b["last_x"]))),
        }
    comparison["passed"] = (
        info["analytical"]["iterations"] == info[engine]["iterations"]
        and all(r["stop"] == "change" for r in info.values())
        and comparison["max_relative_compliance_gap_on_common_steps"] < 1.0e-6
        and comparison["max_abs_last_design_gap"] < 1.0e-5
    )
    write_json(args.out / "comparison.json", comparison)
    print(json.dumps(comparison, indent=2))
    return 0 if comparison["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
