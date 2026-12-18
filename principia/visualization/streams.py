"""Extract streamline levels from conservative MAC face fluxes for the demo."""

import numpy as np


def streamline_paths(u_face, width_mm, height_mm):
    """Return [fractional height, seconds] at each face for forward streamlines.

    Inlet levels avoid the center separatrix. For unsteady flow, recirculation,
    or more than one crossing in a column the path would be ambiguous.
    """
    ny, ncols = u_face.shape
    psi = np.vstack([np.zeros(ncols), np.cumsum(u_face, axis=0)])
    psi /= psi[-1].copy()
    paths = []
    for level in (0.055, 0.18, 0.32, 0.445, 0.555, 0.68, 0.82, 0.945):
        hit = (psi[:-1] <= level) & (psi[1:] > level)
        if not np.all(hit.sum(axis=0) == 1):
            raise ValueError("ambiguous stream function level for this demo")
        j = np.argmax(hit, axis=0)
        col = np.arange(ncols)
        relative = (level - psi[j, col]) / (psi[j + 1, col] - psi[j, col])
        y = (j + relative) / ny
        # Normal speed is piecewise constant along each MAC face.
        speed = u_face[j, col] * 1e3
        dt = 0.5 * width_mm / (ncols - 1) * (1 / speed[:-1] + 1 / speed[1:])
        paths.append(np.column_stack([y, np.r_[0.0, np.cumsum(dt)]]))
    return np.array(paths)


def channel_data(folder):
    import json

    from ..flow import LENGTHS

    out = {}
    for key in LENGTHS:
        for ny in (24, 36, 48):
            for name in ("parallel", "joined"):
                ident = f"{key}-{ny}-{name}"
                path = folder / ident
                info = json.loads((path / "summary.json").read_text(encoding="utf-8"))
                m = info["model"]
                with np.load(path / "flow.npz") as z:
                    for mode, arr in (
                        ("speed", 1000 * np.hypot(z["u"], z["v"])),
                        ("pressure", z["pressure"]),
                        ("rho", z["rho"]),
                    ):
                        info[mode] = arr.ravel().round(6).tolist()
                    info["lines"] = (
                        streamline_paths(z["u_face"], m["width_mm"], m["height_mm"])
                        .round(7)
                        .tolist()
                    )
                out[ident] = info
    return out
