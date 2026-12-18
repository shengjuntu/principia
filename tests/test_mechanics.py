"""Mechanics checks that do not depend on the optimizer."""

import itertools
import unittest
from dataclasses import replace

import numpy as np

from principia.backends.scipy_sparse import assemble, solve
from principia.physics.elasticity import (
    Model,
    beam_tip,
    plane_stress,
    prepare,
    stiffness,
    strain_matrix,
)
from principia.validation.checks import bending_check, metrics


class TestQ4(unittest.TestCase):
    def test_rigid_modes(self):
        D = plane_stress(70000, 0.3)
        k = stiffness(3.0, 7.0, 4.0, D)
        np.testing.assert_array_equal(k, k.T)
        eig = np.linalg.eigvalsh(k)
        np.testing.assert_allclose(eig[:3], 0, atol=1.0e-8)
        self.assertTrue(np.all(eig[3:] > 0))
        for mode in ([1.0, 0.0] * 4, [0.0, 1.0] * 4, [0, 0, 0, 3, -7, 3, -7, 0]):
            np.testing.assert_allclose(k @ mode, 0, atol=1.0e-8)

    def test_affine_strains_on_rectangle(self):
        x = np.array([0, 3, 3, 0])
        y = np.array([0, 0, 7, 7])
        u = np.column_stack((0.13 * x + 0.2 * y - 4, -0.17 * x + 0.3 * y + 1)).ravel()
        for xi, eta in ((0, 0), (0.5, -0.5), (-1, 1)):
            np.testing.assert_allclose(
                strain_matrix(3, 7, xi, eta) @ u, [0.13, 0.3, 0.03], atol=1e-14
            )

    def test_affine_patch(self):
        s = prepare(Model(nx=5, ny=3, width=30, height=12))
        x, y = s.grid.xy.T
        interior = (x > 0) & (x < 30) & (y > 0) & (y < 12)
        u = np.column_stack((0.001 * x + 0.002 * y, 0.001 * y - 0.0015 * x)).ravel()
        forces = assemble(s, np.ones(s.size)) @ u
        np.testing.assert_allclose(forces.reshape(-1, 2)[interior], 0.0, atol=1e-9)

    def test_active_cells(self):
        s = prepare(Model(nx=15, ny=10, shape="bracket", loading="patch"))
        self.assertEqual(s.size, 96)
        np.testing.assert_array_equal(
            np.unique(s.grid.cells), np.arange(len(s.grid.xy))
        )
        np.testing.assert_allclose(s.force[s.force != 0], [-5, -10, -5])
        self.assertTrue(np.all(s.grid.xy[s.fixed // 2, 1] == s.model.height))
        self.assertEqual(np.intersect1d(s.free, s.fixed).size, 0)
        self.assertEqual(len(s.free) + len(s.fixed), len(s.force))
        with self.assertRaises(ValueError):
            beam_tip(s.model)

    def test_global_equilibrium(self):
        for shape in ("bracket", "beam"):
            for load in ("edge", "patch"):
                s = prepare(Model(nx=20, ny=10, width=60, shape=shape, loading=load))
                state = solve(s)
                np.testing.assert_array_equal(state.displacement[s.fixed], 0.0)
                np.testing.assert_array_equal(state.reactions[s.free], 0.0)
                self.assertAlmostEqual(state.reactions[1::2].sum(), 20.0, places=7)
                check = metrics(s, state)
                for key in ("work_error", "residual", "moment_error", "force_error"):
                    self.assertLess(check[key], 1.0e-9)
                self.assertTrue(np.all(state.mises >= 0))

    def test_load_and_modulus_scaling(self):
        m = Model(nx=20, ny=4, width=120)
        a = solve(prepare(m))
        b = solve(prepare(replace(m, load=m.load * 2)))
        self.assertAlmostEqual(4 * a.compliance, b.compliance)
        np.testing.assert_allclose(2 * a.displacement, b.displacement)
        np.testing.assert_allclose(2 * a.mises, b.mises)
        for stiff in (
            replace(m, young=2 * m.young),
            replace(m, thickness=2 * m.thickness),
        ):
            np.testing.assert_allclose(
                a.displacement / 2, solve(prepare(stiff)).displacement
            )

    def test_reference_solutions(self):
        self.assertAlmostEqual(beam_tip(Model()), 2.0 / 7.0)
        e = [bending_check(n)["relative_error"] for n in (2, 4, 8)]
        self.assertLess(e[-1], 0.008)
        self.assertTrue(all(b < 0.3 * a for a, b in itertools.pairwise(e)))

    def test_input_validation(self):
        for values in (
            {"nx": True},
            {"ny": 2.2},
            {"nu": -1},
            {"nu": 0.5},
            {"width": 0},
            {"young": float("nan")},
            {"shape": "bracket", "ny": 3},
            {"loading": "pin"},
        ):
            with self.assertRaises(ValueError):
                Model(**values)
        s = prepare(Model(nx=2, ny=2))
        for q in ([1, 1, 1, 0], [1, 1], [1, 1, 1, np.nan]):
            with self.assertRaises(ValueError):
                solve(s, q)
