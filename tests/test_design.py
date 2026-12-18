"""Compare objective values and sensitivities at controlled, interior states."""

import importlib.util
import unittest

import numpy as np

from principia.backends.jax_dense import build_autodiff
from principia.differentiation.gradients import (
    analytical,
    central_difference,
    objective,
)
from principia.optimization.design import create_design
from principia.optimization.oc import Parameters, optimize
from principia.physics.elasticity import Model, prepare
from principia.validation.checks import norm_error


class TestOptimization(unittest.TestCase):
    def setUp(self):
        s = prepare(Model(nx=10, ny=5, width=48, loading="patch", shape="bracket"))
        self.d = create_design(s, radius=1.75)
        self.x = np.linspace(0.25, 0.65, s.size)

    def test_filter_chain(self):
        d, x = self.d, self.x
        np.testing.assert_allclose(d.physical(np.full(x.size, 0.4)), 0.4)
        self.assertAlmostEqual(d.volume_gradient @ x, d.physical(x).mean(), places=12)
        h = 1e-5
        v = np.cos(np.arange(len(x)))
        dv = (d.physical(x + h * v).mean() - d.physical(x - h * v).mean()) / (2 * h)
        self.assertAlmostEqual(d.volume_gradient @ v, dv, places=9)
        self.assertGreater(np.ptp(d.volume_gradient), 1e-4)

    def test_analytic_gradient(self):
        state, g = analytical(self.d, self.x)
        self.assertTrue(np.all(g <= 1.0e-12))
        self.assertLess(norm_error(central_difference(self.d, self.x), g), 1e-6)
        self.assertAlmostEqual(state.compliance, objective(self.d, self.x))

    def test_oc_budget_and_step(self):
        p = Parameters(iterations=12, tolerance=1e-8, move=0.1)
        steps = list(optimize(self.d, p))
        self.assertEqual(len(steps), p.iterations + 1)
        self.assertLess(steps[-1].value, steps[0].value)
        for step in steps:
            self.assertAlmostEqual(step.rho.mean(), p.fraction, places=9)
            self.assertLessEqual(step.change, p.move + 1e-12)
            self.assertTrue(np.all((step.x >= 0.001) & (step.x <= 1)))
            self.assertAlmostEqual(step.value, objective(self.d, step.x))

    def test_invalid_parameters(self):
        for kw in (
            {"fraction": 0.001},
            {"iterations": 0},
            {"move": 2.0},
            {"gradient": "invalid"},
        ):
            with self.assertRaises(ValueError):
                Parameters(**kw)
        for kw in ({"floor": 0}, {"power": 0.5}, {"radius": -1}):
            with self.assertRaises(ValueError):
                create_design(self.d.system, **kw)
        with self.assertRaises(ValueError):
            self.d.physical(-self.x)
        with self.assertRaises(ValueError):
            central_difference(self.d, self.x, h=0.4)

    def test_dense_limit(self):
        with self.assertRaisesRegex(ValueError, "1200"):
            build_autodiff(create_design(prepare(Model())))

    @unittest.skipUnless(importlib.util.find_spec("jax"), "optional JAX not installed")
    def test_backend_parity(self):
        ad = build_autodiff(self.d)
        val, g = ad(self.x)
        state, hand = analytical(self.d, self.x)
        self.assertLess(abs(val / state.compliance - 1), 1e-8)
        self.assertLess(norm_error(g, hand), 1e-8)
        a = list(optimize(self.d, Parameters(iterations=3)))
        b = list(optimize(self.d, Parameters(iterations=3, gradient="jax")))
        self.assertEqual(len(a), len(b))
        for sa, sb in zip(a, b):
            np.testing.assert_allclose(sa.x, sb.x, atol=1e-8, rtol=0.0)
