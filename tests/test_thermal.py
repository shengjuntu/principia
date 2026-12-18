"""Independent checks for boundary integration, units, gradients and optimizer state."""

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from principia.cli import main
from principia.differentiation.gradients import analytical
from principia.differentiation.thermal import (
    joint_evaluator,
    make_heat_evaluator,
    thermal_design,
)
from principia.experiments import run_case
from principia.optimization.design import create_design
from principia.optimization.mma import MovingAsymptotes
from principia.optimization.oc import Parameters
from principia.physics.elasticity import Model, prepare
from principia.physics.loads import LoadCase
from principia.physics.thermal import (
    Thermal,
    element,
    heat_metrics,
    prepare_heat,
    solve_heat,
)
from principia.plate import plate_config, plate_configs


class TestHeat(unittest.TestCase):
    def setUp(self):
        self.m = Model(nx=11, ny=7, width=120, height=60, thickness=4)
        self.s = prepare(self.m)

    def test_constant_mode_and_energy(self):
        k = element(3, 5, 4, 200)
        assert_allclose(k, k.T, atol=1e-14)
        assert_allclose(k @ np.ones(4), 0, atol=1e-14)
        self.assertEqual(np.count_nonzero(np.linalg.eigvalsh(k) > 1e-12), 3)
        # 1 K/mm along x, integrated over 3 x 5 x 4 mm^3
        t = np.array([0.0, 3, 3, 0])
        self.assertAlmostEqual(t @ k @ t, 0.2 * 60)

    def test_linear_slab_and_flux_units(self):
        h = prepare_heat(self.s, Thermal())
        state = solve_heat(h)
        assert_allclose(state.rise, h.grid.xy[:, 0] * 15 / 120, atol=1e-10)
        assert_allclose(state.flux[:, 0], -6 / (0.06 * 0.004), atol=1e-7)
        assert_allclose(state.flux[:, 1], 0, atol=1e-7)
        self.assertAlmostEqual(heat_metrics(h, state)["source_c"], 40)
        self.assertAlmostEqual(state.compliance, 90)
        self.assertLess(max(state.balance, state.work_error, state.residual), 1e-10)

    def test_patch_not_on_nodes(self):
        h = prepare_heat(self.s, Thermal(source_width=11.7, power_w=4.5))
        self.assertAlmostEqual(h.force.sum(), 4.5)
        self.assertTrue(np.all(h.force >= 0))
        assert_allclose(h.force @ h.grid.xy / 4.5, [120, 30])
        self.assertEqual(np.count_nonzero(h.force), 4)
        self.assertGreater(solve_heat(h).rise.max(), 15 * 4.5 / 6)

    def test_sink_offset_and_doubled_power_on_fixed_design(self):
        spec = Thermal(source_width=9.0)
        h = prepare_heat(self.s, spec)
        hh = prepare_heat(self.s, replace(spec, power_w=12, sink_c=-5))
        scale = np.linspace(0.1, 1, h.size)
        a, b = solve_heat(h, scale), solve_heat(hh, scale)
        assert_allclose(2 * a.rise, b.rise)
        assert_allclose(2 * a.flux, b.flux)
        ma, mb = heat_metrics(h, a), heat_metrics(hh, b)
        self.assertAlmostEqual(ma["resistance_K_W"], mb["resistance_K_W"])
        self.assertAlmostEqual(mb["source_c"], -5 + 2 * (ma["source_c"] - 25))
        self.assertAlmostEqual(mb["extracted_W"], 12)

    def test_bracket_top_sink(self):
        h = prepare_heat(
            prepare(replace(self.m, shape="bracket")), Thermal(source_width=3)
        )
        state = solve_heat(h)
        assert_allclose(h.grid.xy[h.fixed, 1], self.m.height)
        assert_allclose(state.rise[h.fixed], 0)
        assert_allclose(state.extracted[h.free], 0)
        self.assertAlmostEqual(state.extracted.sum(), 6)

    def test_bad_parameters(self):
        for k, v in (
            ("power_w", 0),
            ("conductivity", True),
            ("sink_c", -274),
            ("sink_c", np.nan),
            ("source_width", -1),
            ("penalty", 0.9),
            ("floor", 1),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                Thermal(**{k: v})
        with self.assertRaises(ValueError):
            prepare_heat(self.s, Thermal(source_width=61))


class TestSensitivities(unittest.TestCase):
    def setUp(self):
        s = prepare(Model(nx=7, ny=4, width=40, height=20, loading="patch"))
        self.d = create_design(s, radius=1.8, power=2.8)
        self.hd = thermal_design(
            self.d, prepare_heat(s, Thermal(source_width=7, penalty=2.1, floor=0.003))
        )
        self.x = np.linspace(0.25, 0.8, s.size)
        self.cases = (LoadCase(0, 3), LoadCase(70, 1))

    def joint(self, alpha=0.4, method="analytical"):
        return joint_evaluator(self.d, self.hd, method, self.cases, alpha)

    def test_normalization_and_endpoints(self):
        mech, gm = analytical(self.d, self.x, self.cases)
        heat, gt = make_heat_evaluator(self.hd)(self.x)
        self.assertAlmostEqual(
            mech.compliance, 0.75 * mech.per_case[0] + 0.25 * mech.per_case[1]
        )
        for a in [0, 0.45, 1]:
            fn, (rm, rt) = self.joint(a)
            state, g = fn(self.x)
            self.assertAlmostEqual(fn(np.ones_like(self.x))[0].compliance, 1)
            assert_allclose(state.per_case, (mech.compliance, heat.compliance))
            self.assertAlmostEqual(
                state.compliance,
                (1 - a) * mech.compliance / rm + a * heat.compliance / rt,
            )
            assert_allclose(g, (1 - a) * gm / rm + a * gt / rt, rtol=1e-10)

    def test_directional_difference(self):
        direction = np.cos(np.arange(len(self.x)))
        step = 1e-5
        for fn in (make_heat_evaluator(self.hd), self.joint()[0]):
            fd = (
                fn(self.x + step * direction)[0].compliance
                - fn(self.x - step * direction)[0].compliance
            ) / (2 * step)
            g = fn(self.x)[1]
            assert_allclose(g @ direction, fd, rtol=2e-6)
            self.assertTrue(np.all(g <= 1e-10))

    @unittest.skipUnless(find_spec("jax"), "optional JAX")
    def test_ad_heat_and_joint(self):
        for make in (
            lambda mode: make_heat_evaluator(self.hd, mode),
            lambda mode: self.joint(method=mode)[0],
        ):
            val, g = make("analytical")(self.x)
            for mode in ("jax", "jax-sparse"):
                test, ad = make(mode)(self.x)
                assert_allclose(test.compliance, val.compliance, rtol=1e-9)
                assert_allclose(ad, g, rtol=1e-8, atol=1e-10)


class TestMMA(unittest.TestCase):
    def test_exact_linear_budget_and_dual_stationarity(self):
        x = np.full(4, 0.4)
        dv = np.array([0.15, 0.35, 0.3, 0.2])
        g = -dv * np.array([1.0, 1.1, 0.9, 1.3])
        p = Parameters(optimizer="mma")
        z = MovingAsymptotes().update(x, g, dv, p)
        self.assertAlmostEqual(dv @ z, p.fraction, places=10)
        self.assertTrue(np.all(abs(x - z) < p.move))
        dual = -g * 0.45**2 / (z - x + 0.45) ** 2 / dv
        assert_allclose(dual, dual[0])

    def test_guard_and_oscillation(self):
        alg = MovingAsymptotes()
        p = Parameters(optimizer="mma", move=0.05)
        x = np.full(3, 0.4)
        dv = np.ones(3) / 3
        g = np.array([-5.0, -0.2, -0.01])
        for a in (x, x + 0.01, x + 0.02, x + 0.01):
            z = alg.update(a, g, dv, p)
            self.assertLessEqual(np.max(abs(z - a)), 0.05 + 1e-12)
            self.assertAlmostEqual(dv @ z, 0.4, places=10)
        assert_allclose(alg.distance, 0.45 * 1.2 * 0.7)

    def test_inactive_budget_and_invalid_inputs(self):
        x = np.full(3, 0.4)
        dv = np.ones(3) / 3
        alg = MovingAsymptotes()
        p = Parameters(optimizer="mma")
        assert_allclose(alg.update(x, np.ones(3), dv, p), 0.4 - p.move)
        for vol in (np.zeros(3), dv * np.nan):
            with self.assertRaises(ValueError):
                alg.update(x, -x, vol, p)
        with self.assertRaises(ValueError):
            Parameters(optimizer="unsupported")


class TestPlateExperiment(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.cfg = plate_config()
        self.cfg["model"].update(nx=8, ny=4)
        self.cfg["optimization"].update(iterations=5, tolerance=1e-8)

    def test_repeat_joint_config_and_fields(self):
        self.cfg["loads"] = [{"angle_deg": 0, "weight": 2}, {"angle_deg": 90}]
        info = run_case(self.cfg, self.out)
        cfg = json.loads((self.out / "config.json").read_text())
        self.assertEqual(info, run_case(cfg, self.out / "repeat"))
        with (
            np.load(self.out / "thermal.npz") as heat,
            np.load(self.out / "iterations.npz") as hist,
        ):
            self.assertEqual(hist["history"].shape, (6, 7))
            assert_allclose(hist["history"][:, 2], 0.4, atol=2e-10, rtol=0)
            assert_allclose(
                hist["history"][-1, -2:],
                [info["mechanical_compliance_Nmm"], info["thermal_compliance_WK"]],
            )
            assert_allclose(heat["heat"] @ heat["temperature"] / 6, info["source_c"])
            for i in (1, 2):
                with np.load(self.out / f"case-{i:02d}/fields.npz") as field:
                    assert_allclose(heat["rho"], field["rho"])
        self.assertEqual(info["stop"], "iteration_limit")
        self.assertGreater(info["initial"], info["objective"])

    def test_endpoints_match_single_physics_designs(self):
        for method in ("mma", "oc"):
            self.cfg["optimization"]["optimizer"] = method
            for pct, kind in ((0, "topology"), (1, "heat_topology")):
                joint = dict(self.cfg, thermal_weight=pct)
                other = dict(self.cfg, kind=kind)
                del other["thermal_weight"]
                if pct:
                    other["design"] = {"radius": joint["design"]["radius"]}
                else:
                    del other["thermal"]
                run_case(joint, self.out / "joint")
                run_case(other, self.out / kind)
                with (
                    np.load(self.out / "joint/iterations.npz") as a,
                    np.load(self.out / kind / "iterations.npz") as b,
                ):
                    assert_allclose(a["last_x"], b["last_x"], atol=2e-9)

    def test_cli_override_and_static_rejection(self):
        path = self.out / "input.json"
        path.write_text(json.dumps(self.cfg))
        args = ["run", str(path), "--out", str(self.out / "cli"), "--optimizer", "oc"]
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main(args), 0)
            info = json.loads((self.out / "cli/summary.json").read_text())
            self.assertEqual(info["optimizer"], "oc")
            path.write_text(json.dumps({"kind": "heat", "model": {}, "thermal": {}}))
            self.assertEqual(main(args), 2)

    def test_bad_settings(self):
        for cfg in [dict(self.cfg, thermal_weight=w) for w in (-0.1, 1.1, True)] + [
            dict(self.cfg, kind="heat_topology"),
            dict(self.cfg, kind="heat"),
            dict(self.cfg, load=[]),
            dict(
                self.cfg, kind="heat_topology", design={"power": 3}, thermal_weight=None
            ),
            {
                "kind": "heat_topology",
                "model": {},
                "thermal": {},
                "design": {"power": 2},
            },
        ]:
            with self.assertRaises(ValueError):
                run_case(cfg, self.out)

    def test_study_inputs(self):
        cases = dict(plate_configs())
        self.assertEqual(len(cases), 10)
        for method in ("oc", "mma"):
            for pct in range(0, 101, 25):
                cfg = cases[f"{method}-{pct}"]
                self.assertEqual(cfg, plate_config(pct / 100, method))
