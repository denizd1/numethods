"""Two-point boundary value problem (BVP) solvers for second-order ODEs.

Implements:
- :class:`LinearBVP`: second-order finite differences with Dirichlet or
  Neumann (ghost-point) boundary conditions and O(n) pivoted tridiagonal solve.
- :class:`ShootingBVP`: nonlinear shooting method pairing RK4 or Dormand-Prince
  with Brent / Secant root-finding for the missing initial slope.
- :class:`FiniteDifferenceBVP`: nonlinear second-order finite differences with
  damped Newton iteration and O(n) pivoted tridiagonal Jacobian solves.
"""

from __future__ import annotations
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from .exceptions import ConvergenceError, DomainError, SingularMatrixError
from .ode import DormandPrince, RK4
from .roots import Brent, Secant
from .utils import EPS, pivot_tolerance


def _solve_tridiagonal_pivoted(
    sub: List[float], diag: List[float], sup: List[float], rhs: List[float]
) -> List[float]:
    """O(n) Gaussian elimination with partial pivoting for a tridiagonal system.

    Handles non-diagonally-dominant systems (e.g. Helmholtz or convection-
    dominated BVPs) without failing on zero or tiny diagonal entries.
    """
    n = len(diag)
    if n == 0:
        return []
    a = sub[:]   # subdiagonal (a[0] unused)
    b = diag[:]  # main diagonal
    c = sup[:]   # superdiagonal (c[n-1] unused)
    d = [0.0] * n  # second superdiagonal created by row swaps
    r = rhs[:]

    scale = max(
        max((abs(v) for v in a), default=0.0),
        max((abs(v) for v in b), default=0.0),
        max((abs(v) for v in c), default=0.0),
    )
    tol = pivot_tolerance(scale, n)

    for i in range(n - 1):
        if abs(a[i + 1]) > abs(b[i]):
            # Swap row i and row i + 1
            b[i], a[i + 1] = a[i + 1], b[i]
            c[i], b[i + 1] = b[i + 1], c[i]
            d[i], c[i + 1] = c[i + 1], d[i]
            r[i], r[i + 1] = r[i + 1], r[i]
        if abs(b[i]) <= tol:
            raise SingularMatrixError("Tridiagonal BVP system is singular")
        m = a[i + 1] / b[i]
        b[i + 1] -= m * c[i]
        c[i + 1] -= m * d[i]
        r[i + 1] -= m * r[i]

    if abs(b[n - 1]) <= tol:
        raise SingularMatrixError("Tridiagonal BVP system is singular")

    x = [0.0] * n
    x[n - 1] = r[n - 1] / b[n - 1]
    if n >= 2:
        x[n - 2] = (r[n - 2] - c[n - 2] * x[n - 1]) / b[n - 2]
    for i in range(n - 3, -1, -1):
        x[i] = (r[i] - c[i] * x[i + 1] - d[i] * x[i + 2]) / b[i]
    return x


class LinearBVP:
    """Second-order finite-difference solver for the linear BVP

        y''(x) + p(x) y'(x) + q(x) y(x) = r(x),   x in [a, b].

    Boundary conditions ``bc = (left_bc, right_bc)`` may each be
    ``"dirichlet"`` (``y(a) = ya``, ``y(b) = yb``) or ``"neumann"``
    (``y'(a) = ya``, ``y'(b) = yb``, discretized to O(h^2) via ghost points).
    The resulting tridiagonal system is solved in O(n) with partial pivoting.
    """

    def __init__(
        self,
        p: Callable[[float], float],
        q: Callable[[float], float],
        r: Callable[[float], float],
        a: float,
        b: float,
        ya: float,
        yb: float,
        n: int = 50,
        bc: Tuple[str, str] = ("dirichlet", "dirichlet"),
    ):
        if a >= b:
            raise ValueError("Require a < b")
        if n < 2:
            raise ValueError("n must be at least 2")
        if len(bc) != 2 or any(kind not in ("dirichlet", "neumann") for kind in bc):
            raise ValueError("bc entries must be 'dirichlet' or 'neumann'")
        self.p, self.q, self.r = p, q, r
        self.a, self.b = float(a), float(b)
        self.ya, self.yb = float(ya), float(yb)
        self.n = int(n)
        self.bc = bc

    def solve(self) -> Tuple[List[float], List[float]]:
        n = self.n
        h = (self.b - self.a) / n
        xs = [self.a + i * h for i in range(n + 1)]
        m = n + 1
        sub = [0.0] * m
        diag = [0.0] * m
        sup = [0.0] * m
        rhs = [0.0] * m

        # Interior nodes i = 1 .. n-1
        for i in range(1, n):
            xi = xs[i]
            pi = self.p(xi)
            qi = self.q(xi)
            ri = self.r(xi)
            sub[i] = 1.0 - 0.5 * h * pi
            diag[i] = -2.0 + h * h * qi
            sup[i] = 1.0 + 0.5 * h * pi
            rhs[i] = h * h * ri

        # Left boundary i = 0
        if self.bc[0] == "dirichlet":
            diag[0] = 1.0
            rhs[0] = self.ya
        else:
            p0, q0, r0 = self.p(xs[0]), self.q(xs[0]), self.r(xs[0])
            diag[0] = -2.0 + h * h * q0
            sup[0] = 2.0
            rhs[0] = h * h * r0 + 2.0 * h * (1.0 - 0.5 * h * p0) * self.ya

        # Right boundary i = n
        if self.bc[1] == "dirichlet":
            diag[n] = 1.0
            rhs[n] = self.yb
        else:
            pn, qn, rn = self.p(xs[n]), self.q(xs[n]), self.r(xs[n])
            sub[n] = 2.0
            diag[n] = -2.0 + h * h * qn
            rhs[n] = h * h * rn - 2.0 * h * (1.0 + 0.5 * h * pn) * self.yb

        ys = _solve_tridiagonal_pivoted(sub, diag, sup, rhs)
        return xs, ys


class ShootingBVP:
    """Shooting method for the nonlinear two-point BVP

        y'' = f(x, y, y'),   y(a) = ya,   y(b) = yb.

    Converts the BVP to the initial value system ``[y, y']' = [y', f(x, y, y')]``
    with unknown initial slope ``s = y'(a)`` and solves ``y(b; s) - yb = 0``.
    If ``s0`` and ``s1`` bracket a sign change, :class:`Brent` is used for
    guaranteed convergence; otherwise :class:`Secant` is used.

    ``solver`` may be ``"rk4"`` (fixed step ``h``) or ``"dopri"`` (adaptive
    Dormand-Prince with tolerance ``tol``).
    """

    def __init__(
        self,
        f: Callable[[float, float, float], float],
        a: float,
        b: float,
        ya: float,
        yb: float,
        s0: float = 0.0,
        s1: float = 1.0,
        h: float = 0.02,
        tol: float = 1e-9,
        max_iter: int = 50,
        solver: str = "rk4",
    ):
        if a >= b:
            raise ValueError("Require a < b")
        if h <= 0:
            raise ValueError("h must be positive")
        if tol <= 0:
            raise ValueError("tol must be positive")
        if solver not in ("rk4", "dopri"):
            raise ValueError("solver must be 'rk4' or 'dopri'")
        self.f = f
        self.a, self.b = float(a), float(b)
        self.ya, self.yb = float(ya), float(yb)
        self.s0, self.s1 = float(s0), float(s1)
        self.h = float(h)
        self.tol = tol
        self.max_iter = max_iter
        self.solver = solver
        self.slope: Optional[float] = None
        self.history: List[Dict[str, Any]] = []

    def _integrate(self, s: float) -> Tuple[List[float], List[float]]:
        def rhs(x, u):
            val = self.f(x, u[0], u[1])
            if not math.isfinite(val):
                raise DomainError(f"Non-finite f(x, y, y') at x={x}")
            return [u[1], val]

        if self.solver == "dopri":
            ivp = DormandPrince(rhs, self.a, [self.ya, s], self.h, rtol=self.tol * 0.1, atol=self.tol * 1e-3)
        else:
            ivp = RK4(rhs, self.a, [self.ya, s], self.h)
        ts, us = ivp.solve(self.b)
        return ts, [u[0] for u in us]

    def solve(self) -> Tuple[List[float], List[float]]:
        self.history.clear()
        cache: Dict[float, float] = {}

        def residual(s: float) -> float:
            if s in cache:
                return cache[s]
            _, ys = self._integrate(s)
            res = ys[-1] - self.yb
            cache[s] = res
            self.history.append({"iter": len(self.history), "slope": s, "residual": res})
            return res

        r0 = residual(self.s0)
        if abs(r0) <= self.tol:
            self.slope = self.s0
            return self._integrate(self.slope)
        r1 = residual(self.s1)
        if abs(r1) <= self.tol:
            self.slope = self.s1
            return self._integrate(self.slope)

        if (r0 < 0 < r1) or (r1 < 0 < r0):
            lo, hi = (self.s0, self.s1) if self.s0 < self.s1 else (self.s1, self.s0)
            self.slope = Brent(residual, lo, hi, tol=self.tol, max_iter=self.max_iter).solve()
        else:
            self.slope = Secant(residual, self.s0, self.s1, tol=self.tol, max_iter=self.max_iter).solve()

        return self._integrate(self.slope)

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No shooting trials recorded. Run .solve() first.")
                return self.history
            print("Shooting BVP Trace")
            print(f"{'trial':>6} | {'slope y\'(a)':>14} | {'y(b) - yb':>14}")
            print("-" * 42)
            for row in self.history:
                print(f"{row['iter']:6d} | {row['slope']:14.6e} | {row['residual']:14.6e}")
        return self.history


class FiniteDifferenceBVP:
    """Nonlinear second-order finite-difference solver for

        y'' = f(x, y, y'),   y(a) = ya,   y(b) = yb.

    Discretizes interior nodes with central differences and solves the resulting
    nonlinear system by damped Newton iteration. At every step, the Jacobian is
    tridiagonal (computed via central differences in y and y') and solved in
    O(n) with partial pivoting.
    """

    def __init__(
        self,
        f: Callable[[float, float, float], float],
        a: float,
        b: float,
        ya: float,
        yb: float,
        n: int = 50,
        tol: float = 1e-10,
        max_iter: int = 50,
        y_init: Optional[Sequence[float]] = None,
    ):
        if a >= b:
            raise ValueError("Require a < b")
        if n < 2:
            raise ValueError("n must be at least 2")
        if tol <= 0:
            raise ValueError("tol must be positive")
        self.f = f
        self.a, self.b = float(a), float(b)
        self.ya, self.yb = float(ya), float(yb)
        self.n = int(n)
        self.tol = tol
        self.max_iter = max_iter
        self.y_init = list(map(float, y_init)) if y_init is not None else None
        if self.y_init is not None and len(self.y_init) != self.n + 1:
            raise ValueError(f"y_init must have length n + 1 = {self.n + 1}")
        self.history: List[Dict[str, Any]] = []

    def _residual(self, xs: List[float], y: List[float], h: float) -> List[float]:
        n = self.n
        inv_h2 = 1.0 / (h * h)
        inv_2h = 0.5 / h
        F = []
        for i in range(1, n):
            yp = (y[i + 1] - y[i - 1]) * inv_2h
            val = (y[i - 1] - 2.0 * y[i] + y[i + 1]) * inv_h2 - self.f(xs[i], y[i], yp)
            if not math.isfinite(val):
                raise DomainError(f"Non-finite residual at x = {xs[i]}")
            F.append(val)
        return F

    def _tridiag_jacobian(
        self, xs: List[float], y: List[float], h: float
    ) -> Tuple[List[float], List[float], List[float]]:
        n = self.n
        m = n - 1
        inv_h2 = 1.0 / (h * h)
        inv_2h = 0.5 / h
        sub = [0.0] * m
        diag = [0.0] * m
        sup = [0.0] * m
        step_factor = EPS ** (1.0 / 3.0)

        for k in range(m):
            i = k + 1
            xi = xs[i]
            yi = y[i]
            yp = (y[i + 1] - y[i - 1]) * inv_2h
            dy = step_factor * max(1.0, abs(yi))
            dyp = step_factor * max(1.0, abs(yp))
            df_dy = (self.f(xi, yi + dy, yp) - self.f(xi, yi - dy, yp)) / (2.0 * dy)
            df_dyp = (self.f(xi, yi, yp + dyp) - self.f(xi, yi, yp - dyp)) / (2.0 * dyp)

            if k > 0:
                sub[k] = inv_h2 + inv_2h * df_dyp
            diag[k] = -2.0 * inv_h2 - df_dy
            if k < m - 1:
                sup[k] = inv_h2 - inv_2h * df_dyp

        return sub, diag, sup

    def solve(self) -> Tuple[List[float], List[float]]:
        n = self.n
        h = (self.b - self.a) / n
        xs = [self.a + i * h for i in range(n + 1)]
        if self.y_init is not None:
            y = self.y_init[:]
            y[0], y[n] = self.ya, self.yb
        else:
            # Linear interpolation between boundary values as initial guess
            y = [self.ya + (self.yb - self.ya) * i / n for i in range(n + 1)]

        self.history.clear()
        F = self._residual(xs, y, h)
        f_norm = sum(v * v for v in F) ** 0.5
        if f_norm <= self.tol:
            self.history.append({"iter": 0, "||F||": f_norm, "||dy||": 0.0, "alpha": 1.0})
            return xs, y

        for k in range(self.max_iter):
            sub, diag, sup = self._tridiag_jacobian(xs, y, h)
            try:
                dy = _solve_tridiagonal_pivoted(sub, diag, sup, [-v for v in F])
            except SingularMatrixError:
                raise ConvergenceError("Singular tridiagonal Jacobian in FiniteDifferenceBVP") from None

            alpha = 1.0
            accepted = False
            best_y, best_F, best_norm = y, F, f_norm
            for _ in range(25):
                cand = y[:]
                for idx, delta in enumerate(dy):
                    cand[idx + 1] += alpha * delta
                try:
                    F_cand = self._residual(xs, cand, h)
                    n_cand = sum(v * v for v in F_cand) ** 0.5
                except (DomainError, ArithmeticError, ValueError):
                    alpha *= 0.5
                    continue
                if n_cand < (1.0 - 1e-4 * alpha) * f_norm or alpha < 1e-6:
                    best_y, best_F, best_norm = cand, F_cand, n_cand
                    accepted = True
                    break
                alpha *= 0.5

            if not accepted:
                raise ConvergenceError("Line search failed in FiniteDifferenceBVP")

            step_norm = sum((alpha * d) ** 2 for d in dy) ** 0.5
            y_norm = sum(v * v for v in best_y) ** 0.5
            y, F, f_norm = best_y, best_F, best_norm
            self.history.append({"iter": k, "||F||": f_norm, "||dy||": step_norm, "alpha": alpha})
            if f_norm <= self.tol or step_norm <= self.tol * (1.0 + y_norm):
                return xs, y

        raise ConvergenceError("FiniteDifferenceBVP did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("FiniteDifferenceBVP Newton Trace")
            print(f"{'iter':>6} | {'||F||_2':>13} | {'||dy||_2':>13} | {'alpha':>8}")
            print("-" * 50)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['||F||']:13.6e} | {row['||dy||']:13.6e} | {row['alpha']:8.4f}"
                )
        return self.history
