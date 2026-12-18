"""Generate a dependency-free browser viewer from computed arrays."""

import base64
import json
from pathlib import Path

import numpy as np

from ..drift import study_drift
from ..experiments import run_case, write_json
from ..flow import flow_study
from ..plate import plate_configs, study
from ..validation.checks import verify
from .streams import channel_data


def demo_configs():
    for shape in ("bracket", "beam"):
        for amount in (25, 40, 55):
            model = (
                {"width": 100, "height": 100, "nx": 60, "ny": 60}
                if shape == "bracket"
                else {"width": 160, "height": 80, "nx": 80, "ny": 40}
            )
            yield (
                f"{shape}-{amount}",
                {
                    "kind": "topology",
                    "model": dict(**model, shape=shape, loading="patch"),
                    "design": {"radius": 1.65},
                    "optimization": {
                        "fraction": amount / 100,
                        "iterations": 700,
                        "tolerance": 0.01,
                    },
                },
            )


def joint_configs():
    for name, cfg in demo_configs():
        if name.startswith("bracket-"):
            cfg["loads"] = [
                {"angle_deg": 0, "weight": 1},
                {"angle_deg": 90, "weight": 1},
            ]
            yield name.replace("bracket", "joint"), cfg


def collect(folder):
    folder = Path(folder)
    report = json.loads((folder / "verification.json").read_text(encoding="utf-8"))
    path = folder / "drift" / "mesh-48"
    drift = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    with np.load(path / "basis.npz") as basis:
        drift["rise"] = basis["rise"].round(8).tolist()
    report["drift"] = drift
    report["channels"] = channel_data(folder / "channels")
    report["plates"] = {}
    for name, _ in plate_configs():
        loc = folder / "plates" / name
        info = json.loads((loc / "summary.json").read_text(encoding="utf-8"))
        with np.load(loc / "thermal.npz") as field:
            info["density"] = field["rho"].round(6).tolist()
            info["T"] = field["temperature"].round(6).tolist()
            info["flux"] = field["flux"].round(3).tolist()
        report["plates"][name] = info
    report["cases"] = {}
    for name, _ in demo_configs():
        loc = folder / name
        info = json.loads((loc / "summary.json").read_text(encoding="utf-8"))
        with np.load(loc / "iterations.npz") as data:
            # Store only active cells, losslessly keep full-precision histories separately.
            display = np.rint(255 * data["density"]).astype(np.uint8)
            info["frames"] = base64.b64encode(display.tobytes()).decode("ascii")
            info["hist"] = data["history"].tolist()
            info["active"] = np.flatnonzero(data["active"]).tolist()
        report["cases"][name] = info
    report["joint"] = {}
    for name, _ in joint_configs():
        loc = folder / name
        info = json.loads((loc / "summary.json").read_text(encoding="utf-8"))
        with np.load(loc / "case-01/fields.npz") as data:
            info["last"] = base64.b64encode(
                np.rint(255 * data["rho"]).astype(np.uint8).tobytes()
            ).decode("ascii")
        report["joint"][name] = info
    report["fields"] = []
    for row in report["beam"]:
        with np.load(folder / ("mesh-" + str(row["ny"])) / "fields.npz") as data:
            report["fields"].append(
                {
                    "u": data["displacement"].round(11).tolist(),
                    "stress": data["vm"].round(8).tolist(),
                }
            )
    return report


def render(folder):
    folder = Path(folder)
    data = collect(folder)
    content = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    for name in ("directions", "plates", "drift", "channels"):
        marker = "/*__" + name.upper() + "__*/"
        if content.count(marker) != 1:
            raise ValueError(f"missing {name} script placeholder")
        js = Path(__file__).with_name(name + ".js").read_text(encoding="utf-8")
        content = content.replace(marker, js)
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if content.count("null /*__DATA__*/") != 1:
        raise ValueError("report template requires a single data placeholder")
    path = folder / "principia-lab.html"
    path.write_text(
        content.replace("null /*__DATA__*/", text.replace("</", "<\\/")),
        encoding="utf-8",
    )
    return path


def build(folder, with_jax=False):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    results = verify(with_jax)
    write_json(folder / "verification.json", results)
    if not results["passed"]:
        raise ArithmeticError("verification failed")
    for row in results["beam"]:
        run_case(
            {"kind": "static", "model": {"nx": row["nx"], "ny": row["ny"]}},
            folder / ("mesh-" + str(row["ny"])),
        )
    for name, config in [*demo_configs(), *joint_configs()]:
        result = run_case(config, folder / name)
        print(
            f"{name}: {result['iterations']} iterations, {result['stop']}, C={result['compliance']:.6g}",
            flush=True,
        )
    study(folder / "plates")
    study_drift(folder / "drift")
    flow_study(folder / "channels", heights=(24, 36, 48))
    return render(folder)
