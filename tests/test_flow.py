"""Staggered flow invariants, fixed-flux derivatives and reproducible outputs."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from principia.cli import main
from principia.differentiation.flow import flow_evaluator, fluid_design
from principia.experiments import run_case
from principia.flow import flow_config, initial_layout, metrics
from principia.optimization.oc import Parameters, iterate
from principia.physics.flow import Channel, centers, prepare_flow, profile, solve_flow
from principia.validation.flow import straight_channel
from principia.visualization.streams import streamline_paths
from tools.flow_recheck import binary_layout


class TestChannel(unittest.TestCase):
    def setUp(self):
        self.m = Channel(nx=18, ny=12, width_mm=1.5)

    def test_ports_between_grid_lines(self):
        for name in ["full", "offset", "double"]:
            for side in [0, 1]:
                f = profile(19, name, side)
                self.assertAlmostEqual(f.mean(), 1)
                self.assertTrue((f >= 0).all())
            assert_allclose(
                profile(19, name, 0), profile(19, name, 1)[::-1], atol=1e-13
            )

    def test_poiseuille_convergence(self):
        a = straight_channel(12)
        b = straight_channel(24)
        self.assertAlmostEqual(b["analytic_drop_pa"], 2.4)
        self.assertAlmostEqual(b["analytic_power_nw"], 2.4)
        for key in ("power_relative", "profile_relative", "drop_relative"):
            self.assertLess(b[key], a[key] * 0.45)
            self.assertLess(b[key], 0.01)

    def test_local_and_section_mass(self):
        s = prepare_flow(replace(self.m, ports="offset"))
        r = solve_flow(s, np.linspace(0.05, 0.96, s.size))
        u, v = r.velocity[s.u], r.velocity[s.v]
        assert_allclose(
            np.diff(u, axis=1) / s.dx + np.diff(v, axis=0) / s.dy, 0, atol=2e-8
        )
        assert_allclose(u.sum(axis=0) * s.dy, 1, atol=1e-10)
        assert_allclose(v[[0, -1]], 0)
        self.assertAlmostEqual(r.pressure.mean(), 0)
        self.assertLess(r.work_error, 1e-9)
        self.assertGreater(r.porous, 0)
        self.assertAlmostEqual(r.compliance, r.viscous + r.porous)

    def test_scaling_at_fixed_design(self):
        s = prepare_flow(self.m)
        rho = np.linspace(0.1, 0.9, s.size)
        a = solve_flow(s, rho)
        old = metrics(s, a)
        for key, factor, velocity, pressure, power in [
            ("flow_ul_s", 2, 2, 2, 4),
            ("viscosity_pa_s", 3, 1, 3, 3),
            ("span_mm", 2, 0.5, 0.5, 0.5),
        ]:
            t = prepare_flow(replace(self.m, **{key: getattr(self.m, key) * factor}))
            b = solve_flow(t, rho)
            res = metrics(t, b)
            self.assertAlmostEqual(
                old["effective_drop_pa"] * pressure, res["effective_drop_pa"]
            )
            self.assertAlmostEqual(old["power_nw"] * power, res["power_nw"])
            self.assertAlmostEqual(
                old["max_speed_mm_s"] * velocity, res["max_speed_mm_s"]
            )

    def test_mirror_and_antisymmetric_pressure(self):
        s = prepare_flow(self.m)
        a = solve_flow(s)
        u, v, p = centers(s, a)
        assert_allclose(u, u[::-1], atol=1e-12)
        assert_allclose(v, -v[::-1], atol=1e-12)
        assert_allclose(p, -p[:, ::-1], atol=1e-10)
        self.assertGreater(p[:, 0].mean(), p[:, -1].mean())
        self.assertAlmostEqual(a.porous, 0)

    def test_staggered_weights_count_boundary_half_cells(self):
        s = prepare_flow(self.m)
        a = s.weights @ np.ones(s.size) / (s.dx * s.dy)
        assert_allclose(a[s.u[:, [0, -1]]], 0.5)
        assert_allclose(a[s.v[[0, -1]]], 0.5)
        assert_allclose(a[s.free], 1)
        assert_allclose(s.lap.toarray(), s.lap.toarray().T)

    def test_reject_inputs(self):
        for k, v in [
            ("ports", "one"),
            ("ny", 8),
            ("nx", True),
            ("flow_ul_s", 0),
            ("span_mm", -1),
            ("viscosity_pa_s", np.inf),
            ("interpolation", 0),
            ("resistance", False),
        ]:
            with self.assertRaises(ValueError):
                replace(self.m, **{k: v})
        s = prepare_flow(self.m)
        for rho in [
            np.ones(s.size + 1),
            np.full(s.size, np.nan),
            np.full(s.size, -1.0),
        ]:
            with self.assertRaises(ValueError):
                solve_flow(s, rho)

    def test_streamlines_through_constant_flow(self):
        a = streamline_paths(np.full((20, 41), 0.001), 2, 1)
        assert_allclose(a[:, :, 0], np.repeat(a[:, 0:1, 0], 41, axis=1))
        assert_allclose(a[:, -1, 1], 2)
        self.assertTrue(np.all(np.diff(a[:, :, 1], axis=1) > 0))


class TestFluidDesign(unittest.TestCase):
    def setUp(self):
        self.s = prepare_flow(Channel(nx=12, ny=12, width_mm=1))
        self.d = fluid_design(self.s)
        self.x = np.linspace(0.27, 0.74, self.s.size)

    def test_gradient_sign_and_boundary_differences(self):
        fn = flow_evaluator(self.d)
        _, g = fn(self.x)
        self.assertLessEqual(np.max(g), 0)
        for i in (0, 24, 39, 88, 119, 143):
            v = np.zeros_like(g)
            v[i] = 1e-5
            fd = (fn(self.x + v)[0].compliance - fn(self.x - v)[0].compliance) / 2e-5
            assert_allclose(fd, g[i], atol=1e-6, rtol=1e-5)

    @unittest.skipUnless(find_spec("jax"), "optional JAX")
    def test_sparse_and_dense_derivatives(self):
        _, g = flow_evaluator(self.d)(self.x)
        for method in ("jax", "jax-sparse"):
            _, ad = flow_evaluator(self.d, method)(self.x)
            assert_allclose(ad, g, atol=1e-8, rtol=1e-8)

    def test_starts_and_optimizer_budget(self):
        for name in ["uniform", "parallel", "joined"]:
            for method in ["mma", "oc"]:
                params = Parameters(fraction=1 / 3, iterations=4, optimizer=method)
                x = initial_layout(self.d, name, params.fraction)
                hist = list(iterate(self.d, params, flow_evaluator(self.d), initial=x))
                self.assertLess(hist[-1].value, hist[0].value)
                for t in hist:
                    self.assertAlmostEqual(t.rho.mean(), 1 / 3, places=9)
        with self.assertRaises(ValueError):
            list(iterate(self.d, params, flow_evaluator(self.d), initial=self.x))

    def test_invalid_method_or_initial_layout(self):
        with self.assertRaises(ValueError):
            flow_evaluator(self.d, "fake")
        with self.assertRaises(ValueError):
            fluid_design(self.s, 0.0)
        with self.assertRaises(ValueError):
            initial_layout(self.d, "other", 0.4)
        with self.assertRaises(ValueError):
            flow_evaluator(fluid_design(prepare_flow(Channel())), "jax")

    def test_binary_projection(self):
        x = np.array([[0.8, 0.6, 0], [0.09, 0.11, 0.4]])
        mask = binary_layout(x)
        self.assertEqual(mask.mean(), 1 / 3)
        self.assertTrue(np.all((mask == 0) | (mask == 1)))
        self.assertTrue(np.all(mask[0, :2]))
        with self.assertRaises(ValueError):
            binary_layout(x * 0.5)


class TestFluidFiles(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.path = Path(t.name)
        self.cfg = flow_config("long", "joined", 12)
        self.cfg["optimization"]["iterations"] = 5

    def test_replay_and_units(self):
        self.cfg["model"].update(flow_ul_s=1.45, span_mm=0.44, height_mm=1.2)
        row = run_case(self.cfg, self.path)
        self.assertEqual(row["stop"], "iteration_limit")
        self.assertAlmostEqual(row["effective_drop_pa"] * 1.45, row["power_nw"])
        copy = json.loads((self.path / "config.json").read_text())
        self.assertEqual(row, run_case(copy, self.path / "replay"))
        with (
            np.load(self.path / "flow.npz") as f,
            np.load(self.path / "iterations.npz") as hist,
        ):
            assert_allclose(f["rho"].ravel(), hist["density"][-1], atol=1e-7)
            assert_allclose(f["flux_ul_s"], 1.45)
            self.assertEqual(f["u_face"].shape, (12, 25))
            self.assertAlmostEqual(hist["history"][-1, 2], row["power_nw"])
            self.assertTrue(np.all(abs(hist["history"][:, 3] - 1 / 3) < 1e-8))

    def test_static_and_ignored_settings(self):
        cfg = {"kind": "flow", "model": {"ports": "full", "nx": 10, "ny": 6}}
        r = run_case(cfg, self.path)
        self.assertEqual(r["porous_nw"], 0)
        with self.assertRaises(ValueError):
            run_case({**cfg, "design": {}}, self.path)
        with self.assertRaises(ValueError):
            run_case({**self.cfg, "design": {"unknown": None}}, self.path)

    def test_cli_override(self):
        path = self.path / "in.json"
        path.write_text(json.dumps(self.cfg))
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            self.assertEqual(
                main(["run", str(path), "--optimizer", "oc", "--out", str(self.path)]),
                0,
            )
        info = json.loads((self.path / "summary.json").read_text())
        self.assertEqual(info["optimizer"], "oc")
