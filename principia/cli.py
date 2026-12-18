"""CLI entry point. No network, browser or graphical session required."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .experiments import run_case, write_json
from .validation.checks import verify


def main(argv=None):
    cli = argparse.ArgumentParser(prog="principia")
    cli.add_argument("--version", action="version", version=__version__)
    commands = cli.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="solve a JSON experiment")
    run.add_argument("config", type=Path)
    run.add_argument("--out", type=Path)
    run.add_argument(
        "--gradient",
        choices=("analytical", "jax", "jax-sparse"),
        help="override the topology gradient engine",
    )
    run.add_argument(
        "--optimizer", choices=("oc", "mma"), help="override the density optimizer"
    )
    flow = commands.add_parser(
        "channels", help="compare double-pipe layouts and pressure losses"
    )
    flow.add_argument("--out", type=Path, default=Path("out/channels"))
    flow.add_argument("--mesh", action="store_true", help="repeat at three resolutions")
    drift = commands.add_parser(
        "drift", help="compare heater splits across four plate meshes"
    )
    drift.add_argument("--out", type=Path, default=Path("out/drift"))
    for name in ["verify", "demo", "plates"]:
        parser = commands.add_parser(
            name,
            help="numerical checks"
            if name == "verify"
            else (
                "compare ten thermal/structural designs"
                if name == "plates"
                else "build all experiments and offline HTML report"
            ),
        )
        parser.add_argument("--out", type=Path, default=Path("out") / name)
        if name == "plates":
            continue
        parser.add_argument(
            "--jax",
            action="store_true",
            help="also verify with JAX in double precision",
        )
    args = cli.parse_args(argv)
    try:
        if args.command == "run":
            folder = args.out or Path("out") / args.config.stem
            config = json.loads(args.config.read_text(encoding="utf-8-sig"))
            if args.gradient or args.optimizer:
                if (
                    not isinstance(config, dict)
                    or config.get("kind")
                    not in ("topology", "joint", "heat_topology", "flow_topology")
                    or not isinstance(config.get("optimization", {}), dict)
                ):
                    raise ValueError(
                        "overrides require an optimization experiment with valid settings"
                    )
                for key in ("gradient", "optimizer"):
                    if getattr(args, key):
                        config.setdefault("optimization", {})[key] = getattr(args, key)
            info = run_case(config, folder)
            print(json.dumps(info, indent=2))
            if info["residual"] > 1e-6:
                return 1
        elif args.command == "channels":
            from .flow import flow_study

            print(flow_study(args.out, heights=(24, 36, 48) if args.mesh else (24,)))
        elif args.command == "drift":
            from .drift import study_drift

            print(study_drift(args.out))
        elif args.command == "plates":
            from .plate import study

            print(study(args.out))
        elif args.command == "verify":
            args.out.mkdir(exist_ok=True, parents=True)
            data = verify(args.jax)
            write_json(args.out / "verification.json", data)
            print(json.dumps(data["checks"], indent=2))
            print(
                "JAX:",
                data["gradients"]["jax_relative"] if args.jax else "not requested",
            )
            print(args.out / "verification.json")
            return 0 if data["passed"] else 1
        else:
            from .visualization.report import build

            print(build(args.out, args.jax))
    except (ValueError, TypeError, OSError, ArithmeticError, RuntimeError) as exc:
        print(f"principia: {exc}", file=sys.stderr)
        return 2
    return 0
