"""Unconstrained 1D and multidimensional numerical optimization methods.

Implements:
- 1D derivative-free minimization: :class:`GoldenSection`, :class:`BrentMinimize`
- Multidimensional minimization: :class:`SteepestDescent`, :class:`BFGS`,
  :class:`NewtonOptimize` (with automatic finite-difference gradients/Hessians
  when omitted, Armijo/Wolfe line search, and modified-Hessian damping).
"""

from __future__ import annotations
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from .exceptions import ConvergenceError, DomainError, NotPositiveDefiniteError
from .linalg import Matrix, Vector
from .solvers import Cholesky
from .utils import EPS

_PHI = 0.5 * (math.sqrt(5.0) - 1.0)  # ~0.61803398875
_RESPHI = 1.0 - _PHI                 # ~0.38196601125


# ---------------------------------------------------------------------------
# 1D Minimization
# ---------------------------------------------------------------------------


class GoldenSection:
    """Golden-section search for minimizing a unimodal 1D function on [a, b].

    Reduces the bracket width by a factor of ~0.618 per iteration using only
    one new function evaluation per step.
    """

    def __init__(
        self,
        f: Callable[[float], float],
        a: float,
        b: float,
        tol: float = 1e-10,
        max_iter: int = 500,
    ):
        if a >= b:
            raise ValueError("Require a < b")
        if tol <= 0:
            raise ValueError("tol must be positive")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        self.f = f
        self.a, self.b = float(a), float(b)
        self.tol = tol
        self.max_iter = max_iter
        self.history: List[Dict[str, Any]] = []

    def solve(self) -> Tuple[float, float]:
        a, b, f = self.a, self.b, self.f
        c = b - _PHI * (b - a)
        d = a + _PHI * (b - a)
        fc, fd = f(c), f(d)
        if not (math.isfinite(fc) and math.isfinite(fd)):
            raise DomainError("f returned a non-finite value")
        self.history.clear()

        for k in range(self.max_iter):
            xm = 0.5 * (a + b)
            fm = fc if fc < fd else fd
            self.history.append({"iter": k, "a": a, "b": b, "x": xm, "f(x)": fm, "interval": b - a})
            if (b - a) <= self.tol * (1.0 + abs(xm)):
                x_best = 0.5 * (a + b)
                return x_best, f(x_best)
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - _PHI * (b - a)
                fc = f(c)
            else:
                a, c, fc = c, d, fd
                d = a + _PHI * (b - a)
                fd = f(d)
            if not (math.isfinite(fc) and math.isfinite(fd)):
                raise DomainError("f returned a non-finite value")

        raise ConvergenceError("GoldenSection did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Golden Section Search Trace")
            print(f"{'iter':>6} | {'x':>14} | {'f(x)':>14} | {'interval':>12}")
            print("-" * 55)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['x']:14.8f} | {row['f(x)']:14.6e} | {row['interval']:12.4e}"
                )
        return self.history


class BrentMinimize:
    """Brent's derivative-free 1D minimization on [a, b] (Brent, 1973, Ch. 5).

    Combines successive parabolic interpolation with golden-section fallback
    for superlinear convergence on smooth functions and guaranteed convergence
    on general unimodal functions.
    """

    def __init__(
        self,
        f: Callable[[float], float],
        a: float,
        b: float,
        tol: float = 1e-10,
        max_iter: int = 500,
    ):
        if a >= b:
            raise ValueError("Require a < b")
        if tol <= 0:
            raise ValueError("tol must be positive")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        self.f = f
        self.a, self.b = float(a), float(b)
        self.tol = tol
        self.max_iter = max_iter
        self.history: List[Dict[str, Any]] = []

    def solve(self) -> Tuple[float, float]:
        a, b, f = self.a, self.b, self.f
        x = w = v = a + _RESPHI * (b - a)
        fx = fw = fv = f(x)
        if not math.isfinite(fx):
            raise DomainError("f returned a non-finite value")
        d = 0.0
        e = 0.0
        sqrt_eps = math.sqrt(EPS)
        self.history.clear()

        for k in range(self.max_iter):
            xm = 0.5 * (a + b)
            tol1 = sqrt_eps * abs(x) + self.tol / 3.0
            tol2 = 2.0 * tol1
            self.history.append({"iter": k, "x": x, "f(x)": fx, "interval": b - a})
            if abs(x - xm) <= tol2 - 0.5 * (b - a):
                return x, fx

            use_golden = True
            if abs(e) > tol1:
                r = (x - w) * (fx - fv)
                q = (x - v) * (fx - fw)
                p = (x - v) * q - (x - w) * r
                q = 2.0 * (q - r)
                if q > 0.0:
                    p = -p
                q = abs(q)
                etemp = e
                e = d
                if (
                    abs(p) < abs(0.5 * q * etemp)
                    and p > q * (a - x)
                    and p < q * (b - x)
                ):
                    d = p / q
                    u = x + d
                    if (u - a) < tol2 or (b - u) < tol2:
                        d = tol1 if xm - x >= 0.0 else -tol1
                    use_golden = False

            if use_golden:
                e = (b - x) if x < xm else (a - x)
                d = _RESPHI * e

            u = (x + d) if abs(d) >= tol1 else (x + (tol1 if d > 0.0 else -tol1))
            fu = f(u)
            if not math.isfinite(fu):
                raise DomainError("f returned a non-finite value")

            if fu <= fx:
                if u < x:
                    b = x
                else:
                    a = x
                v, fv = w, fw
                w, fw = x, fx
                x, fx = u, fu
            else:
                if u < x:
                    a = u
                else:
                    b = u
                if fu <= fw or w == x:
                    v, fv = w, fw
                    w, fw = u, fu
                elif fu <= fv or v == x or v == w:
                    v, fv = u, fu

        raise ConvergenceError("BrentMinimize did not converge within max_iter")

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print("Brent 1D Minimization Trace")
            print(f"{'iter':>6} | {'x':>14} | {'f(x)':>14} | {'interval':>12}")
            print("-" * 55)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['x']:14.8f} | {row['f(x)']:14.6e} | {row['interval']:12.4e}"
                )
        return self.history


# ---------------------------------------------------------------------------
# Multidimensional Gradient / Hessian & Line Search Helpers
# ---------------------------------------------------------------------------


def _fd_grad(f: Callable, x: List[float]) -> List[float]:
    """Central finite-difference gradient of scalar f: R^n -> R."""
    n = len(x)
    g = [0.0] * n
    step_scale = EPS ** (1.0 / 3.0)
    for j in range(n):
        h = step_scale * max(1.0, abs(x[j]))
        h = (x[j] + h) - x[j]
        xp = x[:]
        xm = x[:]
        xp[j] += h
        xm[j] -= h
        g[j] = (f(xp) - f(xm)) / (2.0 * h)
    return g


def _fd_hessian(f: Callable, grad: Optional[Callable], x: List[float]) -> Matrix:
    """Symmetric finite-difference Hessian (via central diffs on grad or f)."""
    n = len(x)
    H = [[0.0] * n for _ in range(n)]
    if grad is not None:
        step_scale = EPS ** (1.0 / 3.0)
        for j in range(n):
            h = step_scale * max(1.0, abs(x[j]))
            h = (x[j] + h) - x[j]
            xp = x[:]
            xm = x[:]
            xp[j] += h
            xm[j] -= h
            gp = [float(v) for v in grad(xp)]
            gm = [float(v) for v in grad(xm)]
            for i in range(n):
                H[i][j] = (gp[i] - gm[i]) / (2.0 * h)
    else:
        fx = f(x)
        step_scale = EPS ** 0.25
        hs = []
        for j in range(n):
            h = step_scale * max(1.0, abs(x[j]))
            hs.append((x[j] + h) - x[j])
        for i in range(n):
            hi = hs[i]
            xp = x[:]
            xm = x[:]
            xp[i] += hi
            xm[i] -= hi
            H[i][i] = (f(xp) - 2.0 * fx + f(xm)) / (hi * hi)
            for j in range(i + 1, n):
                hj = hs[j]
                xpp = x[:]
                xpp[i] += hi
                xpp[j] += hj
                xpm = x[:]
                xpm[i] += hi
                xpm[j] -= hj
                xmp = x[:]
                xmp[i] -= hi
                xmp[j] += hj
                xmm = x[:]
                xmm[i] -= hi
                xmm[j] -= hj
                val = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4.0 * hi * hj)
                H[i][j] = H[j][i] = val
    # Enforce exact symmetry
    for i in range(n):
        for j in range(i + 1, n):
            avg = 0.5 * (H[i][j] + H[j][i])
            H[i][j] = H[j][i] = avg
    return Matrix(H)


def _armijo_line_search(
    f: Callable,
    x: List[float],
    fx: float,
    g: List[float],
    p: List[float],
    c1: float = 1e-4,
    alpha0: float = 1.0,
    max_backtracks: int = 40,
) -> Tuple[float, List[float], float]:
    """Backtracking Armijo line search along a descent direction p (g.p < 0)."""
    slope = sum(gi * pi for gi, pi in zip(g, p))
    alpha = alpha0
    for _ in range(max_backtracks):
        x_new = [xi + alpha * pi for xi, pi in zip(x, p)]
        try:
            f_new = float(f(x_new))
        except (ArithmeticError, ValueError):
            alpha *= 0.5
            continue
        if math.isfinite(f_new) and f_new <= fx + c1 * alpha * slope:
            return alpha, x_new, f_new
        alpha *= 0.5
    return alpha, [xi + alpha * pi for xi, pi in zip(x, p)], float(f([xi + alpha * pi for xi, pi in zip(x, p)]))


class _MultidimOptimizer:
    """Shared base class for unconstrained multidimensional minimizers."""

    name = "Optimizer"

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        tol: float = 1e-8,
        max_iter: int = 1000,
    ):
        init = Vector(x0)
        if len(init) == 0:
            raise ValueError("x0 must not be empty")
        if tol <= 0:
            raise ValueError("tol must be positive")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        self.f = f
        self.x0 = init
        self.grad = grad
        self.tol = tol
        self.max_iter = max_iter
        self.history: List[Dict[str, Any]] = []

    def _eval_f(self, x: List[float]) -> float:
        val = float(self.f(x))
        if not math.isfinite(val):
            raise DomainError("Objective function returned a non-finite value")
        return val

    def _eval_g(self, x: List[float]) -> List[float]:
        if self.grad is None:
            g = _fd_grad(self._eval_f, x)
        else:
            g = [float(v) for v in self.grad(x)]
            if len(g) != len(x):
                raise ValueError(f"grad(x) returned {len(g)} entries, expected {len(x)}")
        if any(not math.isfinite(v) for v in g):
            raise DomainError("Gradient returned a non-finite value")
        return g

    def trace(self, print_output: bool = True):
        if print_output:
            if not self.history:
                print("No iterations recorded. Run .solve() first.")
                return self.history
            print(f"{self.name} Trace")
            print(f"{'iter':>6} | {'f(x)':>14} | {'||grad||_2':>13} | {'alpha':>10}")
            print("-" * 53)
            for row in self.history:
                print(
                    f"{row['iter']:6d} | {row['f']:14.6e} | {row['grad_norm']:13.6e} | {row['alpha']:10.3e}"
                )
        return self.history


class SteepestDescent(_MultidimOptimizer):
    """Gradient descent with Armijo backtracking line search.

    Useful as a baseline and for illustrating slow zig-zagging on ill-
    conditioned valleys (such as Rosenbrock's function) compared to BFGS and
    Newton's method.
    """

    name = "Steepest Descent"

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        tol: float = 1e-8,
        max_iter: int = 5000,
    ):
        super().__init__(f, x0, grad=grad, tol=tol, max_iter=max_iter)

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        fx = self._eval_f(x)
        g = self._eval_g(x)
        self.history.clear()
        alpha_guess = 1.0

        for k in range(self.max_iter):
            gnorm = sum(v * v for v in g) ** 0.5
            self.history.append({"iter": k, "x": x[:], "f": fx, "grad_norm": gnorm, "alpha": alpha_guess})
            if gnorm <= self.tol * (1.0 + abs(fx)):
                return Vector(x), fx
            p = [-gi for gi in g]
            alpha, x_new, f_new = _armijo_line_search(self._eval_f, x, fx, g, p, alpha0=alpha_guess)
            g_new = self._eval_g(x_new)
            # Barzilai-Borwein style initial step heuristic for next line search
            s = [xn - xo for xn, xo in zip(x_new, x)]
            y = [gn - go for gn, go in zip(g_new, g)]
            snorm = sum(si * si for si in s) ** 0.5
            xnorm = sum(xi * xi for xi in x_new) ** 0.5
            gnorm_new = sum(v * v for v in g_new) ** 0.5
            if snorm <= self.tol * (1.0 + xnorm) and gnorm_new <= max(self.tol, 1e-6) * (1.0 + abs(f_new)):
                return Vector(x_new), f_new
            sy = sum(si * yi for si, yi in zip(s, y))
            ss = snorm * snorm
            alpha_guess = min(max(ss / sy, 1e-6), 1e3) if sy > 0.0 else 1.0
            x, fx, g = x_new, f_new, g_new

        raise ConvergenceError("SteepestDescent did not converge within max_iter")


class BFGS(_MultidimOptimizer):
    """BFGS quasi-Newton method with inverse-Hessian updates (Nocedal & Wright).

    Maintains a symmetric positive-definite inverse-Hessian approximation
    ``H_k ≈ (∇²f(x_k))^{-1}``, scaled automatically after the first step, with
    Armijo backtracking line search and curvature safeguarding ``s^T y > 0``.
    Achieves superlinear convergence without forming or factorizing Hessians.
    """

    name = "BFGS"

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        n = len(x)
        fx = self._eval_f(x)
        g = self._eval_g(x)
        H = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        self.history.clear()

        for k in range(self.max_iter):
            gnorm = sum(v * v for v in g) ** 0.5
            if gnorm <= self.tol * (1.0 + abs(fx)):
                self.history.append({"iter": k, "x": x[:], "f": fx, "grad_norm": gnorm, "alpha": 0.0})
                return Vector(x), fx

            p = [-sum(H[i][j] * g[j] for j in range(n)) for i in range(n)]
            if sum(gi * pi for gi, pi in zip(g, p)) >= 0.0:
                # Reset to steepest descent if H lost positive definiteness
                H = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
                p = [-gi for gi in g]

            alpha, x_new, f_new = _armijo_line_search(self._eval_f, x, fx, g, p, alpha0=1.0)
            g_new = self._eval_g(x_new)
            gnorm_new = sum(v * v for v in g_new) ** 0.5
            self.history.append({"iter": k, "x": x_new[:], "f": f_new, "grad_norm": gnorm_new, "alpha": alpha})

            s = [xn - xo for xn, xo in zip(x_new, x)]
            y = [gn - go for gn, go in zip(g_new, g)]
            sy = sum(si * yi for si, yi in zip(s, y))
            snorm = sum(si * si for si in s) ** 0.5
            ynorm = sum(yi * yi for yi in y) ** 0.5
            xnorm = sum(xi * xi for xi in x_new) ** 0.5

            if sy > EPS * snorm * ynorm:
                if k == 0:
                    # Nocedal & Wright eq. (6.20): scale initial H_0
                    gamma = sy / (ynorm * ynorm)
                    H = [[gamma if i == j else 0.0 for j in range(n)] for i in range(n)]
                rho = 1.0 / sy
                Hy = [sum(H[i][j] * y[j] for j in range(n)) for i in range(n)]
                yHy = sum(y[i] * Hy[i] for i in range(n))
                factor = rho * (1.0 + rho * yHy)
                for i in range(n):
                    si, Hyi = s[i], Hy[i]
                    row = H[i]
                    for j in range(n):
                        row[j] += factor * si * s[j] - rho * (si * Hy[j] + Hyi * s[j])

            x, fx, g = x_new, f_new, g_new
            if (
                gnorm_new <= self.tol * (1.0 + abs(fx))
                or (snorm <= self.tol * (1.0 + xnorm) and gnorm_new <= max(self.tol, 1e-6) * (1.0 + abs(fx)))
            ):
                return Vector(x), fx

        raise ConvergenceError("BFGS did not converge within max_iter")


class NewtonOptimize(_MultidimOptimizer):
    """Modified Newton's method for unconstrained minimization.

    Solves ``(H(x_k) + tau I) p_k = -g(x_k)`` via :class:`Cholesky`. When
    ``H(x_k)`` is already positive definite, ``tau = 0`` gives pure Newton
    steps with quadratic convergence; when indefinite, ``tau`` is increased
    until ``H + tau I`` is SPD, guaranteeing a descent direction followed by
    Armijo backtracking line search.
    """

    name = "Modified Newton"

    def __init__(
        self,
        f: Callable[[Sequence[float]], float],
        x0: Sequence[float],
        grad: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
        hess: Optional[Callable[[Sequence[float]], Any]] = None,
        tol: float = 1e-10,
        max_iter: int = 200,
    ):
        super().__init__(f, x0, grad=grad, tol=tol, max_iter=max_iter)
        self.hess = hess

    def _eval_H(self, x: List[float]) -> Matrix:
        if self.hess is None:
            return _fd_hessian(self._eval_f, self.grad, x)
        Hval = self.hess(x)
        return Hval if isinstance(Hval, Matrix) else Matrix(Hval)

    def _descent_direction(self, H: Matrix, g: List[float]) -> List[float]:
        n = H.n
        neg_g = Vector([-v for v in g])
        min_diag = min(H.data[i][i] for i in range(n))
        tau = 0.0 if min_diag > 0.0 else (-min_diag + 1e-3)
        for _ in range(30):
            M = H.copy() if tau == 0.0 else Matrix(
                [[H.data[i][j] + (tau if i == j else 0.0) for j in range(n)] for i in range(n)]
            )
            try:
                p = Cholesky(M).solve(neg_g).data
                if sum(gi * pi for gi, pi in zip(g, p)) < 0.0:
                    return p
            except NotPositiveDefiniteError:
                pass
            tau = max(2.0 * tau, 1e-3)
        return [-v for v in g]

    def solve(self) -> Tuple[Vector, float]:
        x = self.x0.data[:]
        fx = self._eval_f(x)
        g = self._eval_g(x)
        self.history.clear()

        for k in range(self.max_iter):
            gnorm = sum(v * v for v in g) ** 0.5
            if gnorm <= self.tol * (1.0 + abs(fx)):
                self.history.append({"iter": k, "x": x[:], "f": fx, "grad_norm": gnorm, "alpha": 0.0})
                return Vector(x), fx

            H = self._eval_H(x)
            p = self._descent_direction(H, g)
            alpha, x_new, f_new = _armijo_line_search(self._eval_f, x, fx, g, p, alpha0=1.0)
            g_new = self._eval_g(x_new)
            gnorm_new = sum(v * v for v in g_new) ** 0.5
            snorm = sum((xn - xo) ** 2 for xn, xo in zip(x_new, x)) ** 0.5
            xnorm = sum(xi * xi for xi in x_new) ** 0.5
            self.history.append({"iter": k, "x": x_new[:], "f": f_new, "grad_norm": gnorm_new, "alpha": alpha})
            x, fx, g = x_new, f_new, g_new
            if (
                gnorm_new <= self.tol * (1.0 + abs(fx))
                or (snorm <= self.tol * (1.0 + xnorm) and gnorm_new <= max(self.tol, 1e-6) * (1.0 + abs(fx)))
            ):
                return Vector(x), fx

        raise ConvergenceError("NewtonOptimize did not converge within max_iter")
