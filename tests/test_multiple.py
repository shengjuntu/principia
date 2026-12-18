"""Cross-check weighted, independent load cases against direct solves."""

import csv
import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from principia.backends.scipy_sparse import solve, solve_many
from principia.differentiation.gradients import (
    analytical,
    central_difference,
    make_evaluator,
)
from principia.experiments import run_case
from principia.optimization.design import create_design
from principia.optimization.oc import Parameters, optimize
from principia.physics.directional import directional_compliance, survey
from principia.physics.elasticity import Model, prepare
from principia.physics.loads import LoadCase, parse_loads, prepare_loads
from principia.validation.checks import norm_error

HAS_JAX = importlib.util.find_spec("jax") is not None


class TestMultiple(unittest.TestCase):
    def setUp(self):
        self.s = prepare(
            Model(nx=12, ny=10, shape="bracket", loading="patch", height=40, width=48)
        )
        self.d = create_design(self.s)
        self.x = np.linspace(0.25, 0.68, self.s.size)
        self.scale = self.d.scale(self.d.physical(self.x))
        self.cases = (LoadCase(0, 3), LoadCase(90, 1), LoadCase(-31, 2))

    def test_physical_patch_preserves_load_and_moment(self):
        for ny in [5, 7, 9, 10, 13, 16, 24, 40, 60, 80]:
            m = Model(
                nx=10, ny=ny, height=100, width=100, loading="patch", patch_width=10 / 3
            )
            s = prepare(m)
            p = -s.force[1::2]
            self.assertTrue(np.all(p >= 0))
            self.assertAlmostEqual(p.sum(), 20.0)
            self.assertAlmostEqual(p @ s.grid.xy[:, 1] / m.load, 50.0)
        edge = prepare(replace(m, loading="edge", patch_width=None))
        np.testing.assert_allclose(
            prepare(replace(m, patch_width=100.0)).force, edge.force
        )

    def test_legacy_width_and_invalid_width(self):
        base = Model(
            nx=60, ny=60, shape="bracket", height=100, width=100, loading="patch"
        )
        np.testing.assert_allclose(
            prepare(base).force,
            prepare(replace(base, patch_width=10 / 3)).force,
            atol=1.0e-12,
        )
        for width in (-1, 0, 41, True):
            with self.assertRaises(ValueError):
                prepare(replace(base, patch_width=width))
        with self.assertRaises(ValueError):
            Model(loading="edge", patch_width=4)

    def test_patch_and_direction(self):
        f, w = prepare_loads(self.s, self.cases)
        np.testing.assert_array_equal(f[:, 0], self.s.force)
        np.testing.assert_allclose(w, [0.5, 1 / 6, 1 / 3])
        np.testing.assert_allclose(
            f.reshape(-1, 2, 3).sum(0)[:, :2], [[0, 20], [-20, 0]]
        )
        np.testing.assert_allclose(
            np.linalg.norm(f.reshape(-1, 2, 3).sum(0), axis=0), 20
        )
        self.assertTrue(np.all(f[::2, 2] <= 0))

    def test_invalid_loads(self):
        for v in (
            None,
            [],
            {},
            [{}],
            [3],
            [{"angle_deg": False}],
            [{"angle_deg": 181}],
            [{"angle_deg": 0, "weight": 0}],
            [{"angle_deg": 0, "weight": np.nan}],
        ):
            with self.assertRaises(ValueError):
                parse_loads(v)

    def test_single_factorization_and_direct_solutions(self):
        f, _ = prepare_loads(self.s, self.cases)
        with patch("principia.backends.scipy_sparse.spsolve", wraps=spsolve) as solver:
            states = solve_many(self.s, self.scale, f)
            solver.assert_called_once()
        for i, state in enumerate(states):
            ref = solve(replace(self.s, force=f[:, i]), self.scale)
            np.testing.assert_allclose(
                state.displacement, ref.displacement, atol=1.0e-10
            )
            np.testing.assert_allclose(state.stress, ref.stress, atol=1.0e-9)
            np.testing.assert_allclose(state.reactions, ref.reactions, atol=1.0e-8)
            self.assertAlmostEqual(
                state.compliance, 2.0 * state.strain_energy, places=9
            )
            self.assertLess(state.residual, 1.0e-9)

    def test_weighted_objective_and_chain(self):
        a, g = analytical(self.d, self.x, self.cases)
        w = np.array([3, 1, 2]) / 6
        self.assertAlmostEqual(a.compliance, w @ a.per_case)
        fd = central_difference(self.d, self.x, cases=self.cases)
        self.assertLess(norm_error(g, fd), 1.0e-6)
        b, bg = analytical(
            self.d,
            self.x,
            tuple(LoadCase(c.angle_deg, 10 * c.weight) for c in reversed(self.cases)),
        )
        self.assertAlmostEqual(a.compliance, b.compliance)
        np.testing.assert_allclose(g, bg, rtol=1.0e-9, atol=1.0e-11)

    def test_angular_superposition(self):
        sweep = survey(self.s, self.scale)
        angles = [-90, -51.8, 0, 9, 47, 90, 177]
        prediction = directional_compliance(sweep["matrix_Nmm"], angles)
        f, _ = prepare_loads(self.s, tuple(LoadCase(a) for a in angles))
        reference = [a.compliance for a in solve_many(self.s, self.scale, f)]
        np.testing.assert_allclose(prediction, reference, rtol=1e-10)
        worst = sweep["worst_angle_deg"]
        self.assertAlmostEqual(
            float(directional_compliance(sweep["matrix_Nmm"], worst)),
            sweep["worst_compliance"],
            places=10,
        )
        self.assertAlmostEqual(
            float(directional_compliance(sweep["matrix_Nmm"], worst + 90)),
            sweep["best_compliance"],
            places=10,
        )
        self.assertLess(sweep["reciprocity_error"], 1e-10)

    def test_orthogonal_mean_is_rotation_invariant(self):
        a, g = analytical(self.d, self.x, [LoadCase(0), LoadCase(90)])
        b, h = analytical(self.d, self.x, [LoadCase(-33), LoadCase(57)])
        self.assertAlmostEqual(a.compliance, b.compliance, places=9)
        np.testing.assert_allclose(g, h, rtol=1e-9, atol=1e-11)

    def test_load_opposites_do_not_cancel(self):
        a, g = analytical(self.d, self.x, [LoadCase(0), LoadCase(180)])
        b, h = analytical(self.d, self.x)
        self.assertAlmostEqual(a.compliance, b.compliance)
        np.testing.assert_allclose(g, h, rtol=1e-9)

    def test_independent_case_exports(self):
        cfg = {
            "kind": "topology",
            "model": {"nx": 10, "ny": 5, "width": 48},
            "loads": [{"angle_deg": 0}, {"angle_deg": 90, "weight": 3}],
            "optimization": {"iterations": 5},
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            summary = run_case(cfg, out)
            self.assertEqual(len(summary["load_cases"]), 2)
            self.assertNotIn("beam_reference", summary)
            with (out / "directions.csv").open(newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 181)
            with np.load(out / "iterations.npz") as it:
                np.testing.assert_allclose(
                    it["per_case"] @ [0.25, 0.75], it["history"][:, 1], rtol=1e-10
                )
                np.testing.assert_allclose(
                    it["history"][:, 2], 0.4, atol=1.0e-10, rtol=0.0
                )
            for i, case in enumerate(summary["load_cases"]):
                with np.load(out / f"case-{i + 1:02d}" / "fields.npz") as z:
                    self.assertAlmostEqual(
                        z["displacement"] @ z["force"], case["compliance"]
                    )
            self.assertEqual(
                summary,
                run_case(json.loads((out / "config.json").read_text()), out / "again"),
            )

    def test_static_horizontal_has_no_beam_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = run_case(
                {
                    "kind": "static",
                    "model": {"nx": 10, "ny": 4, "width": 48},
                    "loads": [{"angle_deg": 90}],
                },
                tmp,
            )
            self.assertNotIn("beam_reference", row)
            self.assertAlmostEqual(row["reaction_x"], -20)
            self.assertAlmostEqual(row["reaction_y"], 0)

    @unittest.skipUnless(HAS_JAX, "optional JAX not installed")
    def test_all_engines_multi(self):
        a, g = analytical(self.d, self.x, self.cases)
        for engine in ("jax", "jax-sparse"):
            b, h = make_evaluator(self.d, engine, self.cases)(self.x)
            self.assertLess(norm_error(g, h), 1e-8)
            self.assertAlmostEqual(a.compliance, b.compliance, places=9)

    @unittest.skipUnless(HAS_JAX, "optional JAX not installed")
    def test_implicit_without_dense_filter_above_limit(self):
        s = prepare(
            Model(nx=40, ny=30, width=80, height=60, shape="bracket", loading="patch")
        )
        self.assertGreater(len(s.force), 1200)
        d = create_design(s)
        with patch.object(
            csr_matrix, "toarray", side_effect=AssertionError("dense array")
        ):
            runs = [
                list(optimize(d, Parameters(iterations=3, gradient=engine), self.cases))
                for engine in ("analytical", "jax-sparse")
            ]
        self.assertEqual(len(runs[0]), len(runs[1]))
        for a, b in zip(*runs):
            np.testing.assert_allclose(a.x, b.x, rtol=1.0e-7, atol=1.0e-9)
            self.assertAlmostEqual(a.value, b.value, places=7)
