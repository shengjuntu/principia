import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from principia.cli import main
from principia.experiments import run_case
from principia.visualization.report import demo_configs


class TestFiles(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.out = Path(t.name)

    def test_export_and_replay(self):
        cfg = {
            "kind": "topology",
            "model": {"nx": 6, "ny": 4, "width": 36},
            "optimization": {"iterations": 2, "tolerance": 1.0e-8},
        }
        summary = run_case(cfg, self.out)
        self.assertEqual(summary["stop"], "iteration_limit")
        cfg2 = json.loads((self.out / "config.json").read_text())
        self.assertEqual(summary, run_case(cfg2, self.out / "second"))
        with (
            np.load(self.out / "fields.npz") as field,
            np.load(self.out / "iterations.npz") as it,
        ):
            self.assertEqual(it["density"].shape, (3, 24))
            np.testing.assert_allclose(field["rho"], it["density"][-1], rtol=1e-6)
            self.assertAlmostEqual(
                field["displacement"] @ field["force"], summary["compliance"]
            )
            self.assertAlmostEqual(it["history"][-1, 1], summary["compliance"])
        for name, n in [("iterations", 3), ("nodes", 35), ("elements", 24)]:
            with (self.out / (name + ".csv")).open(newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), n)

    def test_equal_volume_sheet(self):
        for shape in ("beam", "bracket"):
            cfg = {
                "kind": "topology",
                "model": {
                    "nx": 10,
                    "ny": 10,
                    "width": 48,
                    "shape": shape,
                    "loading": "patch",
                },
                "optimization": {"fraction": 0.25, "iterations": 1},
            }
            result = run_case(cfg, self.out / shape)
            self.assertEqual(result["equal_volume_thickness"], 1.0)
            self.assertAlmostEqual(
                result["equal_volume_compliance"],
                4 * result["solid_compliance"],
                places=10,
            )
            self.assertGreater(result["initial"], result["equal_volume_compliance"])

    def test_cli(self):
        cfg = self.out / "config_input.json"
        cfg.write_text(json.dumps({"kind": "static", "model": {"nx": 10, "ny": 2}}))
        args = ["run", str(cfg), "--out", str(self.out)]
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main(args), 0)
            self.assertTrue((self.out / "summary.json").is_file())
            self.assertEqual(main(args + ["--gradient", "jax"]), 2)
            self.assertEqual(main(["verify", "--out", str(self.out)]), 0)
            data = json.loads((self.out / "verification.json").read_text())
            self.assertTrue(data["passed"])
            self.assertIsNone(data["gradients"]["jax_relative"])

    def test_reject_ignored_setting(self):
        for cfg in (
            {"kind": "static", "model": {}, "optimization": {}},
            {"kind": "abc"},
            {"kind": "topology", "model": {}, "design": []},
        ):
            with self.assertRaises(ValueError):
                run_case(cfg, self.out)

    def test_demo_cases(self):
        self.assertEqual(
            set(dict(demo_configs())),
            {f"{s}-{f}" for s in ("beam", "bracket") for f in (25, 40, 55)},
        )
