"""Moving asymptotes for one exact linear volume bound and decreasing losses.

Each reciprocal subproblem is solved in a single nonnegative dual variable.
This specialized implementation has no slack variables or general constraints.
"""

import numpy as np


class MovingAsymptotes:
    def __init__(self):
        self.previous = None
        self.older = None
        self.distance = None

    def update(self, x, gradient, dv, params):
        if (
            not np.all(np.isfinite(gradient))
            or not np.all(np.isfinite(dv))
            or np.any(dv <= 0)
        ):
            raise ValueError("MMA needs finite sensitivities and positive volumes")
        if self.older is None:
            self.distance = np.full_like(x, 0.45)
        else:
            trend = (x - self.previous) * (self.previous - self.older)
            factor = np.where(trend > 0, 1.2, np.where(trend < 0, 0.7, 1.0))
            self.distance = np.clip(self.distance * factor, 0.015, 1.5)
        self.older = self.previous
        self.previous = x.copy()
        lower = x - self.distance
        guard = np.minimum(0.9 * self.distance, params.move)
        lo = np.maximum(x - guard, 0.001)
        hi = np.minimum(x + guard, 1.0)
        # For a nonnegative derivative both the objective and volume favor lo.
        # Negative derivatives give q/(z-L) with matching first derivative.
        q = np.maximum(-gradient, 0.0) * self.distance**2
        unconstrained = np.where(q > 0, hi, lo)
        if dv @ unconstrained <= params.fraction:
            return unconstrained
        root = np.sqrt(q / dv)
        left = 0.0
        right = float(np.max(root / (lo - lower))) * 1.01
        # Bisect on sqrt(lambda). Volume is monotone and continuous here.
        for _ in range(120):
            mult = 0.5 * (left + right)
            trial = np.clip(lower + root / mult, lo, hi)
            error = float(dv @ trial) - params.fraction
            if abs(error) < 1e-11:
                return trial
            if error > 0:
                left = mult
            else:
                right = mult
        raise ArithmeticError("MMA volume subproblem failed to converge")
