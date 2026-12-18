"""One-way thermal loading, inverse control and agreement of saved fields."""

import json
import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from principia.backends.scipy_sparse import solve
from principia.differentiation.expansion import drift_adjoint, drift_dense_ad
from principia.differentiation.thermal import thermal_design
from principia.drift import Actuation, drift_config, inverse, responses
from principia.experiments import run_case
from principia.optimization.design import create_design
from principia.physics.elasticity import Model, prepare
from principia.physics.expansion import coupling, probe, solve_expanded
from principia.physics.thermal import Thermal, prepare_heat, solve_heat
from principia.plate import plate_config
from principia.validation.expansion import verify_expansion


class TestExpansion(unittest.TestCase):
    def setUp(self):
        self.s = prepare(
            Model(nx=10, ny=6, width=50, height=30, loading="patch", patch_width=7)
        )
        self.alpha = 23e-6
        self.t = np.linspace(0, 30, len(self.s.grid.xy))

    def test_patch_and_derivative_verification(self):
        result, flags = verify_expansion()
        self.assertAlmostEqual(result["held_reference_mpa"], -69)
        self.assertTrue(all(flags.values()))
        self.assertIsNone(result["jax_relative"])

    def test_energy_on_fully_restrained_plate(self):
        s = self.s
        x, y = s.grid.xy.T
        edge = np.flatnonzero((x == 0) | (x == 50) | (y == 0) | (y == 30))
        fixed = (edge[:, None] * 2 + np.arange(2)).ravel()
        s = replace(
            s,
            fixed=fixed,
            free=np.setdiff1d(np.arange(len(s.force)), fixed),
            force=np.zeros_like(s.force),
        )
        hot = solve_expanded(s, np.full_like(x, 40.0), self.alpha)
        expected = 50 * 30 * 4 * 70000 / (1 - 0.3) * (40 * self.alpha) ** 2
        self.assertAlmostEqual(hot.strain_energy, expected)
        assert_allclose(hot.displacement, 0, atol=1e-14)
        self.assertGreater(np.linalg.norm(hot.reactions), 0)

    def test_zero_coefficient_matches_elasticity(self):
        scale = np.linspace(0.09, 0.82, self.s.size)
        cold = solve(self.s, scale)
        for t, alpha in ((self.t, 0), (self.t * 0, self.alpha)):
            hot = solve_expanded(self.s, t, alpha, scale)
            for k in ("stress", "displacement", "mises", "reactions", "strain_energy"):
                assert_allclose(getattr(hot, k), getattr(cold, k), atol=1e-10)

    def test_no_rigid_work_from_internal_thermal_forces(self):
        s = self.s
        f = (coupling(s, self.alpha, np.linspace(0.1, 1, s.size)) @ self.t).reshape(
            -1, 2
        )
        assert_allclose(f.sum(axis=0), 0, atol=1e-10)
        x, y = s.grid.xy.T
        self.assertAlmostEqual(x @ f[:, 1], y @ f[:, 0], places=8)
        out = solve_expanded(s, self.t, self.alpha)
        self.assertLess(max(out.residual, out.force_error, out.moment_error), 1e-9)
        self.assertAlmostEqual(out.reactions[1::2].sum(), s.model.load)

    def test_mirror_heaters_and_off_node_integration(self):
        b = responses(self.s, Thermal(source_width=6.7), Actuation(10.3))
        assert_allclose(b.heat.sum(axis=0), 1)
        assert_allclose(b.heat.T @ self.s.grid.xy, [[50.0, 25.3], [50.0, 4.7]])
        assert_allclose(b.tip[:, 1], b.tip[:, 2] * [1, -1], atol=1e-10)
        self.assertGreater(b.tip[1, 2], 0)
        self.assertLess(b.tip[1, 0], 0)
        self.assertAlmostEqual(b.tip[0, 0], 0)

    def test_invalid_load_or_temperature_shape(self):
        for v in [self.t[:-1], self.t * np.nan]:
            with self.assertRaises(ValueError):
                solve_expanded(self.s, v, self.alpha)
        for width, offset in [(12, 5), (11, 10), (None, 5)]:
            with self.assertRaises(ValueError):
                responses(self.s, Thermal(source_width=width), Actuation(offset))

    def test_signed_gradient_with_conductivity_and_thermal_load_terms(self):
        s = self.s
        heat = prepare_heat(s, Thermal(penalty=2.2, source_width=5), offset=-8)
        d = create_design(s, radius=1.5, power=2.7)
        hd = thermal_design(d, heat)
        x = np.linspace(0.32, 0.68, s.size)

        def value(z):
            rho = d.physical(z)
            temp = solve_heat(heat, hd.scale(rho))
            hot = solve_expanded(s, temp.rise, self.alpha, d.scale(rho))
            return probe(s)[1] @ hot.displacement

        v, g = drift_adjoint(d, heat, self.alpha, x)
        self.assertAlmostEqual(v, value(x))
        h = 1e-5
        a = np.sin(np.arange(s.size))
        assert_allclose(
            g @ a, (value(x + h * a) - value(x - h * a)) / (2 * h), rtol=1e-6
        )

    @unittest.skipUnless(find_spec("jax"), "optional JAX")
    def test_coupled_autodiff(self):
        d = create_design(self.s)
        h = prepare_heat(self.s, Thermal(source_width=7), offset=10)
        args = d, h, self.alpha, np.linspace(0.31, 0.77, self.s.size)
        v, g = drift_adjoint(*args)
        w, a = drift_dense_ad(*args)
        assert_allclose(w, v, rtol=1e-9)
        assert_allclose(g, a, rtol=1e-8, atol=1e-12)


class TestActuation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.cfg = drift_config(12)

    def test_inverse_saturation_and_flat_response(self):
        tip = np.array([[0, 1, 1], [-2, -1, 1]])
        for power, target, fraction, ok in [
            (4, 0, 0.75, True),
            (1, 0, 1, False),
            (1, -4, 0, False),
            (0, -2, 0.5, True),
            (0, 0, 0.5, False),
        ]:
            result = inverse(tip, power, target)
            self.assertEqual(result["best_fraction"], fraction)
            self.assertEqual(result["target_reachable"], ok)
            self.assertAlmostEqual(result["minimum_power_w"], abs(target + 2))
        self.assertIsNone(
            inverse(np.array([[0, 0, 0], [-2, 0, 0]]), 10, 0)["minimum_power_w"]
        )

    def test_inverse_roundtrip(self):
        cfg = self.cfg
        result = run_case(cfg, self.out)
        self.assertTrue(result["target_reachable"])
        self.assertAlmostEqual(result["y_um"], 0, places=7)
        self.assertGreater(result["x_um"], 40)
        self.assertAlmostEqual(result["extracted_w"], 12)
        cfg2 = json.loads((self.out / "config.json").read_text())
        self.assertEqual(result, run_case(cfg2, self.out / "repeat"))
        with (
            np.load(self.out / "basis.npz") as basis,
            np.load(self.out / "expanded.npz") as a,
            np.load(self.out / "thermal.npz") as h,
        ):
            weights = [result["upper_w"], result["lower_w"]]
            assert_allclose(h["rise"], basis["rise"] @ weights, atol=1e-10)
            assert_allclose(
                a["displacement"], basis["motion"] @ np.r_[1, weights], atol=1e-10
            )
            self.assertLess(
                np.linalg.norm(a["reactions"].reshape(-1, 2).sum(axis=0) - [0, 20]),
                1e-6,
            )
        for name in (
            "split.csv",
            "expanded-stress.csv",
            "expanded-nodes.csv",
            "temperatures.csv",
            "flux.csv",
        ):
            self.assertTrue((self.out / name).is_file())

    def test_forward_and_nonzero_target(self):
        self.cfg["actuation"].update(target_y_um=-3.0, lower_fraction=1.0)
        info = run_case(self.cfg, self.out)
        self.assertTrue(info["target_reachable"])
        self.assertGreater(info["y_um"], 0.0)
        self.assertGreater(info["target_error_um"], 3.0)
        self.cfg["actuation"]["lower_fraction"] = None
        inv = run_case(self.cfg, self.out)
        self.assertAlmostEqual(inv["y_um"], -3.0)
        self.assertAlmostEqual(inv["x_um"], info["x_um"])

    def test_power_zero_and_low_power(self):
        for p in (0.0, 6.0):
            self.cfg["thermal"]["power_w"] = p
            info = run_case(self.cfg, self.out)
            self.assertFalse(info["target_reachable"])
            self.assertLess(info["y_um"], 0)
            self.assertEqual(info["lower_fraction"], 1.0 if p else 0.5)
            if not p:
                self.assertAlmostEqual(info["x_um"], 0)
                self.assertEqual(info["peak_c"], 25)
                with np.load(self.out / "thermal.npz") as t:
                    assert_allclose(t["heat"], 0)
                    assert_allclose(t["flux"], 0)

    def test_bad_config(self):
        for key, field, value in [
            ("model", "shape", "bracket"),
            ("thermal", "power_w", -1),
            ("thermal", "penalty", 1),
            ("actuation", "target_y_um", True),
            ("actuation", "lower_fraction", 1.01),
            ("actuation", "offset_mm", 0),
            ("actuation", "expansion_per_k", np.nan),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                cfg = drift_config(10)
                cfg[key][field] = value
                run_case(cfg, self.out)
        with self.assertRaises(ValueError):
            run_case({**self.cfg, "loads": []}, self.out)

    def test_optional_joint_postcheck_preserves_objective(self):
        cfg = plate_config(0.75)
        cfg["model"].update(nx=12, ny=6)
        cfg["optimization"]["iterations"] = 3
        cfg["loads"] = [{"angle_deg": 0}, {"angle_deg": 90}]
        before = run_case(cfg, self.out / "before")
        after = run_case({**cfg, "expansion_per_k": 23e-6}, self.out)
        self.assertEqual(before["objective"], after["objective"])
        for i, row in enumerate(after["load_cases"]):
            self.assertGreater(row["expanded_x_um"], row["cold_x_um"])
            self.assertAlmostEqual(row["expanded_y_um"], row["cold_y_um"])
            self.assertTrue((self.out / f"case-{i + 1:02d}" / "expanded.npz").is_file())
