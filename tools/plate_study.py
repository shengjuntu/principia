"""Re-optimize three plate objectives per mesh at a fixed physical filter radius."""

from argparse import ArgumentParser
from pathlib import Path

from principia.experiments import run_case, save_table
from principia.plate import plate_config


def evaluate(ny, folder):
    if ny < 16:
        raise ValueError("use at least 16 elements in the height direction")
    rows = []
    for weight in (0, 0.75, 1):
        cfg = plate_config(weight)
        model = cfg["model"]
        model.update(nx=2 * ny, ny=ny)
        radius_mm = 4.125
        cfg["design"]["radius"] = radius_mm * ny / model["height"]
        info = run_case(cfg, folder / f"{ny}-{int(weight * 100)}")
        rows.append(
            {
                "nx": model["nx"],
                "ny": ny,
                "filter_mm": radius_mm,
                "source_mm": cfg["thermal"]["source_width"],
                "load_mm": model["patch_width"],
                "thermal_weight": weight,
                "iterations": info["iterations"],
                "stop": info["stop"],
                "fraction": info["fraction"],
                "source_c": info["source_c"],
                "displacement_um": info["weighted_displacement_mm"] * 1000,
                "cooling_K": 0.0,
                "displacement_ratio": 1.0,
            }
        )
        row = rows[-1]
        row["cooling_K"] = rows[0]["source_c"] - row["source_c"]
        row["displacement_ratio"] = row["displacement_um"] / rows[0]["displacement_um"]
        print(
            f"{2 * ny} x {ny}  w={weight:g}  {row['source_c']:.2f} C  "
            f"{row['displacement_um']:.3f} um  {row['stop']} {row['iterations']}",
            flush=True,
        )
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("out/plate-study"))
    parser.add_argument("--heights", type=int, nargs="+", default=[16, 24, 32])
    args = parser.parse_args()
    rows = [r for ny in args.heights for r in evaluate(ny, args.out)]
    save_table(args.out / "plate-mesh.csv", rows[0].keys(), (r.values() for r in rows))
    return (
        0
        if all(r["stop"] == "change" and abs(r["fraction"] - 0.4) < 1e-7 for r in rows)
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
